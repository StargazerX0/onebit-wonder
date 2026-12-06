# Experiment: exact near-duplicate join over 1-bit MinHash signatures (10M C4 documents)

**Result: holds, but is not faster than MinHash-LSH.** The 1-bit tensor core compares all 5×10¹³ pairs of 10M
documents exactly in 12.7 s on one H100. A tuned CPU MinHash-LSH pipeline takes 1.2–8.7 s for the same corpus, but
misses 8–37% of the J ≥ 0.8 pairs. The value of the exact join is auditing (a complete pair list to measure what LSH
misses), not speed. See [Conclusion / limitations](#conclusion--limitations).

## Question

LLM pretraining pipelines remove near-duplicate documents with MinHash-LSH (FineWeb/datatrove, SlimPajama), which is
approximate: pairs above the threshold can be missed. With 1024-bit 1-bit MinHash signatures, can the GPU instead
compare **every** pair of 10M documents exactly, and how does that compare with LSH in time and completeness?

## Method

1. `minhash.cpp`: tokenise → 5-word shingles → 64-bit hash → One Permutation Hashing with K = 1024 bins + optimal
   densification (Shrivastava, ICML 2017). Outputs per document a 1-bit signature (lowest bit of each bin's minimum;
   b-bit minwise hashing with b = 1, Li & König 2010) and the standard 32-bit MinHash values. Details, statistics and an
   estimator check: [DATA.md](DATA.md).
2. **GPU exact join** with the unmodified all-pairs tool from `apps/allpairs` (`$BUILD/allpairs`), at Hamming
   ≤ 102 on the 1024-bit signatures. The 1-bit estimator is `J ≈ 1 − 2·H/1024`, so H ≤ 102 ⇔ estimated J ≥ 0.80
   (H ≤ 77 ⇔ 0.85, H ≤ 51 ⇔ 0.90).
   **AND+popcount mapping:** the tensor core computes `c = popc(a AND b)` (`wgmma ... b1.b1.and.popc`); Hamming
   distance is `popc(a) + popc(b) − 2c`. A 1024-bit signature is 4 wgmma K-steps of 256 bits. Every one of the
   N(N−1)/2 pairs goes through the tensor core; no pruning, no approximation.
3. **CPU baseline** `minhash_lsh.cpp`: standard MinHash-LSH banding (b bands × r rows over the 32-bit values),
   candidate pairs from shared buckets, then optional verification on all 1024 values (fraction of equal bins ≥ 0.8)
   and union-find clustering. Configurations: 14×8 (the datatrove/FineWeb default), 9×13 (the datasketch optimum for
   0.8 with 128 permutations, as in SlimPajama), 20×5 and 32×4.
4. `recall_vs_exact.py`: LSH recall against the engine's exact pair list, after removing documents with degenerate
   signatures (popcount outside [384, 640]) from both sides.

What production pipelines use (checked against their sources):

* **FineWeb / datatrove.** `MinhashConfig` defaults are `n_grams=5, num_buckets=14, hashes_per_bucket=8`, and
  `examples/fineweb.py` sets `hash_config=HashConfig(hash_fc="sha1", precision=64)`. That is 112 hashes, and the
  S-curve passes 0.5 at J ≈ 0.72. The dedup is candidates-only: `MinhashDedupBuckets` sorts signatures and writes a
  pair for each doc with its *predecessor* in the bucket (a chain, not all pairs). Union-find (`MinhashDedupCluster`)
  then keeps one doc per cluster. There is no Jaccard verification.
* **SlimPajama.** The blog says: "MinHashLSH ... with a Jaccard similarity threshold of 0.8", on "pre-processed
  lower-cased 13-grams". The code (Cerebras modelzoo `data_dedup/to_hash.py`, `generate_duplicate_pairs.py`) uses
  datasketch-style `MinHash(num_perm=128)`, and `optimal_param(threshold, 128, 0.5, 0.5)` picks the bands and rows.
  For 0.8 that gives **b = 9, r = 13** (computation reproduced). `get_features` applies `nltk.ngrams` to the
  preprocessed *string*, so its 13-grams are **character** 13-grams, not word 13-grams.

## Files

| file | what |
|---|---|
| `download_c4.sh` | downloads `en/c4-train.00000..00028-of-01024.json.gz` (+ dataset card, SHA256SUMS) |
| `minhash.cpp` | tokenise → 5-word shingles → 64-bit hash → OPH K = 1024 + optimal densification → signatures |
| `minhash_lsh.cpp` | CPU MinHash-LSH banding baseline (candidates / verify / union-find), OpenMP |
| `run_lsh.sh` | the b×r sweep on 1M and 10M → `results/textdedup_lsh.csv` |
| `recall_vs_exact.py` | LSH recall vs the engine's exact list → `results/textdedup_recall.csv` |
| `textlib.py` | Python tokeniser identical to `minhash.cpp`, exact Jaccard, fetch a document back by row |
| `check_tokenizer.py` | parity check: Python word count vs `n_words` written by `minhash.cpp` |
| `show_pair.py` | `show_pair.py i j`: both texts (first 600 chars), exact 5-shingle Jaccard, signature estimates |
| `estimator_check.py`, `estimator_seed_control.py` | exact Jaccard vs 1-bit and 32-bit estimates on LSH-collision pairs; independent-seed control |
| `make_synth_c4.py` | synthetic C4-format shard for the quick run (no download) |
| `DATA.md` | source, license, shard list and checksums, signature construction, corpus statistics, estimator check |

## Build

```bash
make -j && make experiments     # from the repo root -> $BUILD/allpairs, $BUILD/minhash, $BUILD/minhash_lsh, ... (BUILD=build by default)
# or by hand:
g++ -O3 -march=native -fopenmp -std=c++17 -o $BUILD/minhash     experiments/textdedup/minhash.cpp -lz
g++ -O3 -march=native -fopenmp -std=c++17 -o $BUILD/minhash_lsh experiments/textdedup/minhash_lsh.cpp
nvcc -O3 -std=c++17 -arch=sm_90a -Xcompiler -fopenmp,-march=native -o $BUILD/allpairs apps/allpairs/allpairs.cu
```

`minhash` needs zlib (`-lz`); `minhash_lsh` uses AVX-512 intrinsics. Python scripts need `numpy`; `pigz` is used
for reading shards if present (falls back to Python gzip).

## Quick run (synthetic, no download)

`make_synth_c4.py` writes one C4-format shard of 100,000 random-word documents with ~5% planted near-duplicates
(an earlier document with 0–4% of its words replaced) and ~3% documents of 1–4 words. It only exercises the
pipeline; real web text behaves differently.

```bash
S=/tmp/td_synth
python3 experiments/textdedup/make_synth_c4.py $S/raw
$BUILD/minhash $S/raw $S 100000 16 1 synth                 # -> sig1bit_synth.bin, minhash_synth.u32, doc_index_synth.tsv
$BUILD/allpairs $S/sig1bit_synth.bin 100000 k=1024 ham=102 verify=1 out=$S/engine_pairs.bin
$BUILD/minhash_lsh $S/minhash_synth.u32 100000 14 8 16 verify thr=0.8 out=$S/lsh_b14r8.bin
$BUILD/minhash_lsh $S/minhash_synth.u32 100000 9 13 16 verify thr=0.8 out=$S/lsh_b9r13.bin
RECALL_CSV=$S/recall.csv python3 experiments/textdedup/recall_vs_exact.py \
    $S/engine_pairs.bin $S/sig1bit_synth.bin 100000 $S/lsh_b14r8.bin $S/lsh_b9r13.bin
```

Real output (1x H100 80GB, CUDA 12.4, shared machine, 2026-12-06). Excerpt: only the key lines of each tool are
shown, long lines are cut at `...`, output paths are replaced by the ones in the commands; the first `[cluster]`
line is from 14×8, the second from 9×13:

```
100000 docs in 1 shard(s) -> /tmp/td_synth/raw: 5024 planted near-duplicates, 2989 short docs
signed 100000 docs from 1 shards in 6.3 s
docs_lt5_words=3131 (one shingle of all words)
exact_dup_sig1bit: groups=516 redundant_rows=3649 rows_in_groups=4165 largest_group=1579
ALL-PAIRS: N=100000 K=1024 Hamming<=102 (num=4 den=5)  GPUs=1  time 0.021 s  pairs 5.0000e+09  -> 2.3260e+11 pairs/s (2.3260e+11 per GPU)  hits=2452562  stored=2452562  overflowed_chunks=0
hit histogram (Hamming distance : count): 0:2449933 1:0 2:0 3:2 4:0 5:1 6:3 7:3 8:7 9:10 10:9 ...
VERIFY (CPU brute force, 1.1 s, 4.516e+09 pairs/s on 208 threads): reference hits 2452562, GPU hits 2452562 -> IDENTICAL
[verify]  0.00 s  pairs with est_J >= 0.80: 3282 of 4637 candidates (70.78%)
[cluster] 0.00 s  docs removed (union-find, keep 1 per component): candidates=4324 (4.324%) verified=3143 (3.143%)
[cluster] 0.00 s  docs removed (union-find, keep 1 per component): candidates=2983 (2.983%) verified=2681 (2.681%)
N=100000, degenerate signatures removed: 3386
engine pairs H<=102: 2452562 total, 3147 after removing degenerate docs
[100000, 'lsh_b14r8.bin', 3109, 3147, 0.9527, 2344, 0.9996, 1606, 1.0, 111]
[100000, 'lsh_b9r13.bin', 2611, 3147, 0.8119, 2344, 0.9275, 1606, 0.9869, 56]
```

Even on this toy corpus the two effects of the real run show up: ~3k short documents produce 2.45 M spurious
Hamming-0 pairs until they are filtered, and LSH 9×13 misses a clear share of the J ≥ 0.8 pairs.

## Full run (C4, 10M documents)

`$DATA` is any directory with enough space (the 29 shards are 8.7 GB; `minhash_10M.u32` is 41 GB). Scripts read
`TEXTDEDUP_DATA` (default `$BITCORE_DATA/textdedup`, `BITCORE_DATA` defaults to `./data`).

```bash
export TEXTDEDUP_DATA=$DATA/textdedup; D=$TEXTDEDUP_DATA; E=experiments/textdedup; mkdir -p $D/lsh
# 1. corpus: 29 shards, 8.7 GB
nice -n 10 $E/download_c4.sh $D/raw 29
# 2. signatures (~1.5 min wall with 29 threads; peak RSS ~45 GB (estimate: 10.3M docs x 4.2 KB), all shards are
#    signed in RAM, then written in order)
nice -n 10 $BUILD/minhash $D/raw $D 10000000 29 29 10M 2> $D/logs_minhash_10M.log
#   -> sig1bit_10M.bin (N x 128 B), sig1bit_1M.bin (first 1M rows), minhash_10M.u32 (N x 1024 uint32),
#      doc_index_10M.tsv (row, shard, line, n_words, url), minhash_stats_10M.txt
#   MINHASH_SEED=s (s != 0) gives an independent hash function / probe sequence (used in the estimator check);
#   the default (unset or 0) reproduces the published files bit-for-bit.
# 3. GPU exact join (-> results/textdedup_allpairs.csv, console output as in results/textdedup_allpairs_10M.txt)
$BUILD/allpairs $D/sig1bit_10M.bin 10000000 k=1024 ham=102 out=$D/engine_pairs_10M.bin csv=results/textdedup_allpairs.csv
# 4. LSH baseline sweep (appends rows to results/textdedup_lsh.csv; 16 threads, OMP_WAIT_POLICY=passive)
nice -n 10 $E/run_lsh.sh
#   single run: $BUILD/minhash_lsh MINHASH_FILE N BANDS ROWS THREADS [verify] [thr=0.8] [cap=20000] [out=pairs.bin] [csv=file] [capped_log=file]
#   N < rows in file uses the prefix (N=1000000 -> 1M prefix).
# 5. LSH recall vs the exact list (-> results/textdedup_recall.csv)
python3 $E/recall_vs_exact.py $D/engine_pairs_10M.bin $D/sig1bit_10M.bin 10000000 $D/lsh/pairs_10M_b*_t0.8.bin

# tokeniser parity (Python vs C++ word counts) and looking at a pair
nice -n 10 python3 -I $E/check_tokenizer.py $D/doc_index_10M.tsv c4-train.00001-of-01024.json.gz 100000
python3 -I $E/show_pair.py 14731 16081
# estimator check: candidates from LSH (b=32, r=4) on the 1M prefix, then exact Jaccard; independent-seed control
nice -n 10 $BUILD/minhash_lsh $D/minhash_10M.u32 1000000 32 4 48 out=$D/lsh/cand_1M_b32r4.pairs
nice -n 10 python3 -I $E/estimator_check.py $D/lsh/cand_1M_b32r4.pairs 1000000 --out $D/lsh/estimator_check_1M.tsv
mkdir -p $D/seedtest; for s in 0 1 2 3 4 5; do MINHASH_SEED=$s nice -n 10 $BUILD/minhash $D/raw $D/seedtest 1000000 3 3 s$s; done
nice -n 10 python3 -I $E/estimator_seed_control.py $D/lsh/estimator_check_1M.tsv $D/seedtest
```

File formats:

* `sig1bit_10M.bin`: row-major N x 128 bytes. Bit k of a row = byte k//8, bit k%8 (LSB first) = lowest bit of OPH
  bin k's minimum. `1 − 2·Hamming/1024` estimates Jaccard.
* `minhash_10M.u32`: row-major N x 1024 little-endian uint32 = low 32 bits of each bin's minimum. The fraction of
  equal bins estimates Jaccard. (Bit k of sig1bit == minhash[k] & 1, checked.)
* `doc_index_10M.tsv`: header + one line per row: `row  shard  line_in_shard(0-based)  n_words  url`.
* Engine pair file (`allpairs out=`): records `{uint32 i, uint32 j, int32 hamming}`, original row ids, i < j.
* LSH pair files `lsh/pairs_<1M|10M>_b<b>r<r>_t0.8.bin`: records `{uint32 i, uint32 j, float32 est_J}`, i < j, sorted;
  est_J = fraction of equal bins over all 1024 values, only pairs with est_J ≥ 0.8.
  numpy: `np.fromfile(f, dtype=[('i','<u4'),('j','<u4'),('e','<f4')])`.
* `lsh/capped_*.tsv`: every bucket larger than the cap (band, size, first two rows).

## Results

Hardware: 1x NVIDIA H100 80GB HBM3, CUDA 12.4 (GPU join); 2x Xeon Platinum 8481C (CPU LSH). Measured 2026-12-06.

### GPU exact join (`results/textdedup_allpairs.csv`, `results/textdedup_allpairs_10M.txt`)

| N | K | threshold | GPUs | time | pairs | pairs/s | hits (H ≤ 102) | hits at H = 0 | hits after removing degenerate docs |
|---|---|---|---|---|---|---|---|---|---|
| 10,000,000 | 1024 | H ≤ 102 (est. J ≥ 0.80) | 1 | **12.74 s** | 5.0×10¹³ | 3.92×10¹² | 6,727,772 | 2,191,322 | 3,945,335 |

* The 12.74 s excludes loading, popcount-sorting and packing the signatures (17.2 s on the CPU, same file).
* Correctness: 10⁶ random pairs and all 10⁶ stored hits re-computed on the CPU, 0 disagreements
  (`textdedup_allpairs_10M.txt`). On the 1M prefix the complete pair list was identical to a CPU brute force
  (`allpairs verify=1`; that log is not stored in `results/`).
* "after removing degenerate docs" is the `truth_J80` column of `results/textdedup_recall.csv`.

### CPU MinHash-LSH (`results/textdedup_lsh.csv`; threshold 0.8, verify on all 1024 values, 16 threads)

The machine was shared with other heavy jobs: the 1-minute load average was 155–228 during these rows (recorded in
the CSV), so all LSH timings are contended. A second identical sweep reproduced every count exactly and the times
within about 25%. Earlier 48-thread runs at load ~430 were 5–20x slower and much noisier; they are kept separately
in `results/textdedup_lsh_48t_contended.csv` and should not be used.

| N | b×r | bucket s | verify s | distinct candidate pairs | pairs est_J ≥ 0.8 | docs removed: candidates-only / verified | largest bucket |
|---|---|---|---|---|---|---|---|
| 1M | 14×8 | 0.15 | 0.003 | 157,375 | 40,761 | 14,355 / 5,278 | 267 |
| 1M | 20×5 | 0.22 | 0.008 | 483,538 | 42,004 | 25,628 / 5,301 | 497 |
| 1M | 9×13 | 0.10 | 0.001 | 38,804 | 28,118 | 6,718 / 4,657 | 50 |
| 1M | 32×4 | 0.38 | 0.013 | 808,003 | 42,006 | 34,195 / 5,301 | 598 |
| 10M | 14×8 | 2.4 | 0.30 | 15,294,886 | 3,812,762 | 267,078 / 94,129 | 2,485 |
| 10M | 20×5 | 3.8 | 0.93 | 48,012,963 | 3,922,777 | 440,969 / 94,710 | 4,740 |
| 10M | 9×13 | 1.1 | 0.08 | 3,698,093 | 2,613,457 | 133,413 / 83,605 | 435 |
| 10M | 32×4 | 6.9 | 1.79 | 82,319,663 | 3,923,030 | 574,017 / 94,711 | 5,928 |

* Load time (reading b·r columns out of the 41 GB file, ~1 s at 10M) is reported separately as `seconds_load` and
  is not included in `seconds_bucket`.
* Cap rule: a bucket with more than 20,000 members gets only star pairs. No bucket hit it, so all pairs were
  enumerated. The largest buckets (2–6k docs) are templated spam; e.g. rows 1733 and 5789 are "free HD wallpaper"
  pages with exact J = 0.63. An earlier 10M run with cap = 1000 capped 3 buckets for 14×8 (5.5 M pairs not
  enumerated) and 33 buckets for 20×5 (65 M pairs not enumerated), which is why the default is 20,000.
* Without verification, candidate pairs over-delete: 14×8 removes 2.7% of docs, against 0.94% after verification
  at 0.8. 9×13, the datasketch optimum for 0.8, finds only 67% of the ≥ 0.8 pairs that 32×4 finds, as its S-curve
  predicts (P = 0.40 at J = 0.8).

### Engine vs LSH at 10M (`results/textdedup_lsh.csv`, `results/textdedup_recall.csv`)

| method | time (bucket + verify) | recall J ≥ 0.80 | recall J ≥ 0.85 | recall J ≥ 0.90 | LSH pairs not in the engine list |
|---|---|---|---|---|---|
| GPU exact join (1x H100) | 12.7 s | 1 (by definition) | 1 | 1 | – |
| LSH 14×8 (16 threads) | 2.7 s | 0.901 | 0.994 | 1.000 | 217,529 |
| LSH 9×13 | 1.2 s | 0.632 | 0.826 | 0.946 | 90,998 |
| LSH 20×5 | 4.8 s | 0.924 | 0.999 | 1.000 | 236,948 |
| LSH 32×4 | 8.7 s | 0.924 | 0.999 | 1.000 | 237,028 |

Truth sets: engine pairs at H ≤ 102 / 77 / 51 (3,945,335 / 2,132,918 / 654,785 pairs), both sides with degenerate
documents removed. LSH times are bucket + verify from `textdedup_lsh.csv` (load excluded).

Estimate (not measured): an exact join over 10⁹ documents is 5×10¹⁷ pairs, about 1.5 days on one H100 at the
measured 3.9×10¹² pairs/s.

## Conclusion / limitations

* **Holds, but not faster than LSH.** At J ≥ 0.8 LSH candidates are few and its cost grows roughly linearly with N;
  the exact join is N². On 10M documents LSH takes 1.2–8.7 s on 16 CPU threads versus 12.7 s on the GPU. The engine
  wins only on completeness: LSH misses 8–37% of the J ≥ 0.8 pairs (14×8 misses 10%, 9×13 misses 37%). The value is
  **exact auditing** of an LSH pipeline (a complete list to measure its recall against), not throughput.
* **Degenerate signatures must be filtered.** Short or repetitive documents have only a handful of distinct
  shingles; most of their 1024 bins are filled by densification and their 1-bit signatures are (nearly) constant.
  Roughly 3% of documents (the short ones) are affected. In the 10M corpus, 1,504 rows have the all-zero and 1,457
  the all-one signature; these ~3,000 documents alone produce about 2.2 M spurious Hamming-0 "duplicates"
  (2,191,322 hits at H = 0). Filter by signature popcount (here: outside [384, 640]), `n_words` or the number of
  distinct shingles before interpreting counts.
* **Estimator mismatch near the threshold.** "Exact" refers to the 1-bit signatures; the engine thresholds the 1-bit
  estimate, while LSH verification uses the 32-bit equal-bin estimate. The two estimators disagree near 0.8, so the
  J ≥ 0.80 recall figures include estimator noise (and 217k–237k LSH pairs are not in the engine list).
  **J ≥ 0.85 is the clean comparison.** Neither side computes exact text Jaccard; see DATA.md for the estimator
  check (1-bit RMSE about 1.8x the 32-bit one).
* **LSH timings were taken on a heavily loaded machine** (load average 155–228), so they are not clean timings.
* The corpus is the first 10M documents of C4 `en`; C4 is already exact-deduplicated at the span level, which shapes
  the near-duplicate distribution.
* Data: C4 is released under ODC-By (and the Common Crawl terms of use); no data is included in this repository.
