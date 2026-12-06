# apps/maxsim: exhaustive binary ColBERT late interaction (MaxSim)

`maxsim2` scores **every** passage of a collection against every query with ColBERT-style late interaction, where each
128-d token embedding is reduced to 128 sign bits, returns the exact binary top-k' per query, and re-ranks those k'
candidates with the float embeddings. There is no index and no candidate generation: every (query token, document
token) pair is evaluated on the H100 1-bit tensor core.

On the **full MS MARCO passage collection** (8,841,823 passages, 596.8M token vectors, ColBERTv2 checkpoint, all 6,980
dev.small queries, query encoding excluded):

- **One H100, all queries in one batch:** binary top-100 + float re-rank runs at **510 QPS** with MRR@10 **0.3991**
  (float exhaustive MaxSim: 0.3993; ColBERTv2 paper: 0.397). Six H100s: 2,485 QPS.
- **Same GPU, FP16:** a fused FP16 Triton MaxSim kernel does the float exhaustive search at 31.8 QPS (16x slower); PyTorch
  at 8.9 QPS.
- **Against PLAID on the same machine** (official colbert-ai 0.2.22, MRR@10 0.3925-0.3960): colbert-ai searches one
  query at a time, and **one query at a time the two are in the same range**: 6.9-10.8 ms per query here, 6.5-16.1 ms
  for PLAID's default settings, at slightly higher quality here. The 510 QPS figure is **batched** throughput, a mode
  colbert-ai does not have; it is not a like-for-like comparison with PLAID's 62-155 QPS.
- **Cost:** the float re-rank keeps **153 GB of float16 token vectors in host memory** (PLAID's index is 22 GB). The
  binary codes take 20.1 GB of GPU memory. Binary scores alone lose 0.019 MRR@10 (0.3803), and Recall@1000 is capped
  by the binary stage at 0.9792 (float exhaustive: 0.9844).

`maxsim` is the earlier fixed-slot prototype (one document = 128 token slots, binary stage only); its numbers are for a
2,007,011-passage subset and are kept [below](#2m-passage-subset-fixed-slot-prototype-maxsim).

Binary and exhaustive late interaction are not new; see [Related work](#related-work).

## How the problem maps to AND + popcount

ColBERT scores a document d for a query q as `sum_i max_j <q_i, d_j>` over the 32 query token vectors q_i and the
document token vectors d_j. Here each token is stored as 256 bits `[b, ~b]`, where b = the 128 sign bits of the token
embedding, so that

    popcount([b_q, ~b_q] AND [b_d, ~b_d]) = 128 - Hamming(b_q, b_d)

and the binary score is

    score(q, d) = sum_{i < 32} max_{j < 128} popcount(q_i AND d_j)        (integer, 0..4096)

Unused document slots are all-zero (popcount 0, never the maximum, because real tokens score >= 0). One document =
128 token slots = one 128-column library tile; two queries (2 x 32 tokens) = one 64-row query tile; K = 256 bits =
exactly one `wgmma ... b1.b1.and.popc`. The epilogue stays in registers: max over the 128 columns of each row, sum over
the 32 rows of each query, then an exact top-k through per-query candidate buffers (the engine's top-k compaction,
`kernels/bitcore_topk.cuh`). The ranking order is (score descending, document row ascending); ties are common (78 % of
adjacent pairs in the MS MARCO top-1000 lists have equal scores, measured on the reference file), so the tie rule
matters for element-exact checks.

`maxsim2` (`maxsim2.cu`) removes the fixed 128 slots. A document with n tokens occupies ceil(n / 8) blocks of 8 token
vectors; documents are grouped into length classes, and each class is searched with a `wgmma` whose N covers whole
documents (several short documents per instruction, one long document per instruction above 128 tokens; documents of
up to 256 token slots are supported), so the tensor-core work follows the padded token count (71.0 slots per passage on
MS MARCO for 67.5 real tokens) instead of 128 slots per passage. With several GPUs the documents of every length class
are dealt round-robin to the GPUs, each GPU returns its exact top-k, and the host merges them. The optional second
stage (`kprime=`) gathers the float16 token vectors of the k' binary candidates from host memory (memory-mapped
`doc_emb.f16`) and computes the float MaxSim with an FP32 SGEMM on the GPU.

## Build

From the repository root, `make` puts `maxsim` and `maxsim2` in `$BUILD` (default `build/`); `maxsim2` links cuBLAS.
`make experiments` also builds the CPU baseline `cpu_maxsim` (needs AVX-512 VPOPCNTDQ). The Python side (data
preparation, ColBERTv2 encoder, float/binary baselines, Triton kernel, checks) needs torch 2.5.1 + transformers 4.46.3;
see [DATA.md](DATA.md). The PLAID baseline needs colbert-ai 0.2.22 in a separate virtualenv.

| file | purpose |
|---|---|
| `maxsim2.cu` | variable-length 1-bit tensor-core MaxSim, multi-GPU, exact top-k, optional float re-rank; CPU check |
| `maxsim.cu` | fixed-slot prototype (binary stage only); built-in synthetic mode and CPU check |
| `gen_synth_full.py` | synthetic encoding directory for `maxsim2` (no download, no model) |
| `colbert_enc.py` | ColBERTv2 encoder with plain transformers (replicates colbert-ai preprocessing) + `pack_codes` |
| `encode_full.py` | full collection: parallel tokenisation, sharded multi-GPU encoding, queries |
| `full_search.py` | full collection: exhaustive float / binary reference search (torch or Triton), merge, re-rank, metrics |
| `verify_full.py` | independent numpy checks of the full-collection files and of the reference top-1000 |
| `run_full.sh`, `eval_full.py` | the engine measurement sweep and the quality of its result files |
| `time_qenc.py` | query-encoding time, measured separately |
| `cpu_maxsim.cpp` | CPU baseline: exhaustive Hamming MaxSim with AVX-512 VPOPCNTDQ and OpenMP |
| `plaid_full.py`, `plaid_run.py` | PLAID baseline with the official colbert-ai package (index + one-query-at-a-time search) |
| `full_csv.py`, `plot_full.py` | collect the baseline rows into `results/maxsim_full_baselines.csv`; draw `results/maxsim_full_qps_mrr.png` |
| `prepare_data.py` | raw MS MARCO / BEIR -> common TSV layout (2M subset rule) |
| `encode_corpus.py`, `run_encode_msmarco.sh` | subset / BEIR: sharded multi-GPU encoding, merge, queries |
| `maxsim_lib.py` | length-bucketed GPU layout, exhaustive float / binary MaxSim, exact top-k, float re-rank, metrics (trec_eval conventions: linear-gain nDCG, rel > 0 relevant, recall = \|rel and top-k\| / \|rel\|) |
| `maxsim_triton.py` | fused FP16 tensor-core MaxSim Triton kernel (baseline) |
| `baselines.py` | subset: float / binary / re-rank runs -> `results/maxsim_baselines.csv` |
| `verify.py` | subset: independent numpy checks of the encoded files and of the reference top-1000 |

## Quick run on synthetic data (no download)

Fixed-slot prototype: passing `synth` as the document and query file makes `maxsim` generate random documents with random lengths (1-128
tokens, some near-duplicate tokens) and queries that are noisy copies of document tokens. `check=Q` recomputes the full
ranking of the first Q queries on the CPU and compares the top-k element by element (document and order).

```bash
$BUILD/maxsim synth 200000 synth 1000 k=100 check=20
```

Expected output (synthetic data, not a benchmark; 1x H100, measured 2026-12-06):

```
maxsim: 200000 docs (0.8 GB of codes on GPU), 1000 queries, batch 1000, k=100 cap=2048 LG=8 | pack+upload 0.3 s (no index)
binary MaxSim exhaustive top-100: 61.25 ms for 1000 queries -> 16327.1 queries/s, 3.265e+09 query-doc scores/s, 1.338e+13 token-pair comparisons/s (3.424e+15 bit-MAC/s), overflowed queries=0
  check vs CPU brute force: 20 queries x top-100, 0 mismatches -> EXACT
```

The same for `maxsim2`, including the float re-rank: `gen_synth_full.py` writes a small encoding directory (random
documents of 3-180 tokens, queries that are noisy copies of document tokens, unit-norm float16 vectors whose signs are
the bits).

```bash
python3 apps/maxsim/gen_synth_full.py /tmp/synth_full 200000 1000
$BUILD/maxsim2 /tmp/synth_full k=100 kprime=100 kout=10 check=20
```

Expected output (synthetic data, not a benchmark; 1x H100, measured 2026-12-06):

```
maxsim2: 200000 docs, 18286603 tokens (mean 91.43/doc), padded to 18989912 token slots (94.95/doc); 1000 queries, batch 1000, k=100 cap=2048, 1 GPU(s)
  codes on GPU: 0.61 GB total (0.61 GB per GPU); load 0.1 s, pack+upload 1.2 s (this is the whole 'index build')
END-TO-END (binarized queries in -> binary exhaustive -> float rerank -> results out) top-100: 334.89 ms for 1000 queries -> 2986.0 queries/s | per batch of 1000: mean 334.894 ms, median 334.893 ms, p99 334.893 ms | overflowed queries=0
  binary stage (pack+upload queries, exhaustive top-100, download, merge): 61.01 ms -> 16392.1 queries/s alone, 3.278e+09 query-doc scores/s, 2.550e+15 bit-MAC/s (padded slots)
  float rerank stage (kprime=100 -> top-10; host gather of fp16 token vectors, fp32 SGEMM, max/sum, sort): 273.89 ms -> 3651.1 queries/s alone
  check vs CPU brute force: 20 queries x top-100, 0 mismatches -> EXACT
```

## Full MS MARCO collection (8.8M passages)

Hardware: NVIDIA H100 80GB HBM3 (one GPU unless stated), host 2x Xeon Platinum 8481C (104 cores), CUDA 12.4,
torch 2.5.1+cu124, Triton 3.1.0. Measured 2026-12-06. 8,841,823 passages, 596,847,412 token vectors (mean 67.5 per
passage), `doc_maxlen = 180` (the checkpoint's own setting), all 6,980 dev.small queries. **All QPS and latency numbers
exclude query encoding**, which is listed separately below. Everything is measured on this machine except the rows
marked *published*.

Raw files: `results/maxsim_full_bitcore.csv` (engine timings), `results/maxsim_full_bitcore_quality.txt` (engine
quality), `results/maxsim_full_baselines.csv` (float / binary / CPU / PLAID baselines and published rows),
`results/maxsim_full_engine_*.log` (engine output), `results/maxsim_full_prep.txt` (encoding, verification and PLAID
index-build logs), `results/maxsim_full_query_encoding.txt`.

![QPS vs MRR@10 and Recall@100](../../results/maxsim_full_qps_mrr.png)

### Batched throughput and quality (all 6,980 queries in one batch)

| configuration | QPS, 1 GPU | QPS, 6 GPUs | MRR@10 | R@50 | R@100 | R@1000 |
|---|---|---|---|---|---|---|
| engine: binary exhaustive top-1000, no re-rank | 540.7 | 3,085 | 0.3803 | 0.8517 | 0.9026 | 0.9792 |
| engine: binary top-10 -> float re-rank | 536.4 | 3,044 | 0.3949 | - | - | - |
| engine: binary top-20 -> float re-rank | 534.1 | 2,972 | 0.3980 | - | - | - |
| engine: binary top-50 -> float re-rank | 525.1 | 2,771 | 0.3988 | 0.8517 | - | - |
| **engine: binary top-100 -> float re-rank** | **509.5** | **2,485** | **0.3991** | 0.8661 | 0.9026 | - |
| engine: binary top-200 -> float re-rank | 480.6 | 2,104 | 0.3992 | 0.8668 | 0.9135 | - |
| engine: binary top-500 -> float re-rank | 412.1 | 1,351 | 0.3992 | 0.8677 | 0.9156 | - |
| engine: binary top-1000 -> float re-rank | 325.9 | 939 | 0.3992 | 0.8677 | 0.9161 | 0.9792 |
| float exhaustive, fused FP16 Triton kernel (corpus streamed from host memory) | 31.8 | - | 0.3992 | 0.8677 | 0.9160 | 0.9844 |
| float exhaustive, PyTorch FP16 GEMM (1 GPU streamed / 4 GPUs resident) | 8.9 | 35.8 (4 GPUs) | 0.3993 | 0.8678 | 0.9160 | 0.9844 |
| binary exhaustive on +-1 FP16 vectors: Triton (1 GPU) / PyTorch (6 GPUs resident) | 35.9 | 47.4 | 0.3803 | 0.8517 | 0.9026 | 0.9792 |
| CPU AVX-512 VPOPCNTDQ Hamming MaxSim, binary only: 104 cores / 32 threads / 1 thread | 19.5 / 7.5 / 0.247 | - | 0.3803 | | | |
| ColBERTv2 paper (*published*, arXiv:2112.01488, Table 4) | - | - | 0.397 | 0.868 | - | 0.984 |
| PLAID paper, k = 1000 (*published*, arXiv:2205.09707, Table 3; 1x TITAN V, 38.4 ms per query) | 26 | - | 0.398 | - | 0.913 | 0.975 |

A "-" in a recall column means the configuration returns fewer documents than the cutoff. The engine quality is that
of its own result files (FP32 re-rank); the reference re-rank in `maxsim_full_baselines.csv`, computed in FP16, gives
MRR@10 values up to 0.0001 higher (for example 0.3992 at k' = 100).

Reading the table:

- Binary top-100 + float re-rank on one H100 is 16x the FP16 Triton float kernel (509.5 vs 31.8 QPS) and 57x the PyTorch
  implementation (8.9 QPS), at the same MRR@10 to within 0.0002. The full FP16 corpus (152.8 GB) does not fit in one
  80 GB GPU, so the single-GPU float baselines stream it from the host page cache inside the timed loop.
- The binary stage alone is 15x the same search done with +-1 FP16 vectors in the Triton kernel (540.7 vs 35.9 QPS)
  and 28x the 104-core AVX-512 CPU implementation (19.5 QPS); all three return the same top-1000.
- **Six GPUs are not six times one GPU once the re-rank matters:** 5.7x for the binary stage, 4.9x end to end at
  k' = 100, 2.9x at k' = 1000, because the host-side gather of float vectors does not scale with the GPUs (at
  k' = 1000 on six GPUs the re-rank is 70% of the time).
- Sign binarisation costs 0.019 MRR@10 (0.3803 vs 0.3993). Re-ranking the top-100 recovers it; Recall@1000 stays at
  the binary stage's 0.9792 (float exhaustive: 0.9844), which a re-rank cannot repair.

### One query at a time, and PLAID on the same machine

colbert-ai's PLAID search handles one query at a time (its `search_all` batches only the query encoding and then loops
over the queries), so the like-for-like comparison is this table, not the batched one. PLAID: official colbert-ai
0.2.22, nbits = 2, one H100, all 6,980 queries, limited to 8 CPU threads. Engine: one H100, the first 512 queries one
at a time; the quality columns are those of the same configuration over all queries.

| configuration | search latency, mean / p99 | QPS (= 1000 / mean) | MRR@10 | R@100 | R@1000 |
|---|---|---|---|---|---|
| engine, k' = 10, 1 GPU | 6.94 / 8.13 ms | 144 | 0.3949 | - | - |
| engine, k' = 100, 1 GPU | 7.23 / 7.37 ms | 138 | 0.3991 | 0.9026 | - |
| engine, k' = 1000, 1 GPU | 10.84 / 11.74 ms | 92 | 0.3992 | 0.9161 | 0.9792 |
| engine, k' = 10 / 100 / 1000, 6 GPUs (mean) | 1.54 / 1.86 / 5.55 ms | 649 / 537 / 180 | as above | | |
| PLAID k = 10, defaults (ncells 1) | 6.5 / 9.6 ms | 154.5 | 0.3925 | - | - |
| PLAID k = 100, defaults (ncells 2) | 9.0 / 14.0 ms | 111.5 | 0.3956 | 0.9059 | - |
| PLAID k = 1000, defaults (ncells 4) | 16.1 / 26.4 ms | 62.1 | 0.3958 | 0.9125 | 0.9758 |
| PLAID k = 1000, ncells 8, ndocs 16384 (highest-quality setting tried) | 31.3 / 50.1 ms | 31.9 | 0.3960 | 0.9132 | 0.9835 |
| PLAID `search_all` k = 10 / 100 / 1000 (**includes** batched query encoding) | - | 135 / 97 / 60 | as above | | |
| CPU Hamming MaxSim, 104 cores, one query at a time (binary only) | 81 ms | 12.3 | 0.3803 | | |

- One query at a time on one GPU, the engine and PLAID are in the same latency range (6.9-10.8 ms vs 6.5-16.1 ms). The
  engine's MRR@10 is 0.002-0.004 higher; PLAID's R@100 at k = 100 is higher (0.9059 vs 0.9026) and its
  highest-quality setting reaches a higher R@1000 (0.9835 vs 0.9792).
- A single query is bandwidth-bound here: it has to read the whole 20 GB of codes (about 6.9 ms), whatever the tensor
  core could do. The engine's advantage appears with batching: per batch of 1 / 2 / 8 / 64 queries at k' = 100, one GPU
  takes 7.23 / 7.52 / 18.8 / 130.6 ms and six GPUs take 1.86 / 1.90 / 3.95 / 25.8 ms.
- **"510 QPS vs 62-155 QPS" compares batched throughput with one-query-at-a-time throughput.** It is the right
  comparison for offline or high-load batch serving, and the wrong one for single-query latency.
- PLAID measured here reproduces the published quality (k = 1000: 0.3958 / 0.9125 / 0.9758 vs 0.398 / 0.913 / 0.975 in
  the paper). The PLAID sweep ran with other search processes on the same host; the three default rows above are from
  a rerun with at most one other process and agree with the first sweep within 10%.

### Memory, build time, query encoding

| | engine | PLAID (colbert-ai) |
|---|---|---|
| preparation after encoding | read codes from disk 4 s, pack + upload 9 s on one GPU (11-13 s on six); no index | index build 1,177.6 s on 6 H100s; index 22 GB |
| GPU memory | 20.09 GB of binary codes | - |
| on disk | 9.55 GB binary codes + 152.8 GB float16 token vectors | 22 GB |
| **host memory for search** | **152.8 GB float16 token vectors (memory-mapped) for the re-rank** | index (22 GB) |

Both need the collection encoded once with the ColBERTv2 encoder (here: tokenisation 50 s on 160 CPU workers, encoding
125-145 s per shard on 6 GPUs). PLAID's residual compression is exactly what makes its index 7x smaller than the raw
float16 vectors that the re-rank here reads; without the re-rank the engine needs only the 9.55 GB of codes, at
MRR@10 0.3803.

Query encoding (ColBERTv2 BERT-base, one H100, `results/maxsim_full_query_encoding.txt`; not included in any number
above): 6,980 queries in one batch 0.226 s (0.032 ms per query); batches of 64: 10.5 ms per batch; batches of 8:
6.2 ms per batch; one at a time: 4.96 ms per query. One query at a time, encoding (about 5 ms) costs about as much as
the search (about 7 ms).

Variable-length packing: with the fixed 128-slot layout the full collection needs 36.2 GB and runs at 350.5 QPS
(timing only: 6 queries overflowed their candidate buffer in that run, `exact = 0` in the CSV); the length-class
layout needs 20.1 GB and runs at 540.7 QPS. The binary stage executes 2.8e15 bit-MAC/s on one GPU, about 36% of the
register-loop peak (7.69e15): the limit is the epilogue (per-document row max and shuffle), not `wgmma`.

### Correctness

- Binary stage: the top-1000 (passage ids and scores) of all 6,980 queries equals the reference
  `ref_binary_top1000.bin`, on 1, 5 and 6 GPUs (`check vs reference file ... EXACT` in
  `results/maxsim_full_engine_*.log`, `exact = 1` in the CSV). The reference comes from the torch +-1 FP16 path; the
  Triton +-1 path gives a byte-identical file; `verify_full.py` recomputes 300 queries with numpy popcount; the CPU
  baseline's top-1000 also equals it.
- Re-rank: the 1-GPU and 6-GPU result files are identical (`maxsim_full_bitcore_quality.txt`). The re-rank is **not**
  element-exact against the reference: it computes in FP32 on vectors stored as FP16, the reference in FP16, so
  near-ties can swap. The effect on MRR@10 is at most 0.0001.
- The query bits used by the binary stage are checked against the signs of the query embeddings on every run.

### How PLAID was run

`plaid_full.py`, colbert-ai 0.2.22, checkpoint `colbert-ir/colbertv2.0`, raw `collection.tsv`, `doc_maxlen = 180`,
`nbits = 2`; colbert-ai encodes the passages itself. Index: 262,144 centroids, built on 6 H100s in 1,177.6 s. Search
settings are colbert-ai's k-dependent defaults unless stated (k = 10: ncells 1, centroid_score_threshold 0.5, ndocs 256;
k = 100: 2, 0.45, 1024; k = 1000: 4, 0.4, 4096). `Searcher.encode` and `Searcher.dense_search` are timed separately;
the latency above is `dense_search` only.

**This is not an unmodified colbert-ai run.** Only faiss-cpu was installed, and its CPU k-means did not finish in
reasonable time (one iteration took 2,764 s in an earlier attempt on the 2M subset). Two changes were made to the
installed package:

1. `colbert/indexing/collection_indexer.py`, `compute_faiss_kmeans`: replaced by a Lloyd k-means on the GPU in torch
   (same L2 objective, 20 iterations as the checkpoint's metadata specifies, random distinct sample points as the
   initial centroids, FP16 distances, 17.5 s per iteration). Unlike faiss, an empty cluster keeps its old centroid (12
   of 262,144 at the end).
2. `colbert/utils/distributed.py`: the process-group timeout was raised to 3 hours, because the other ranks wait in an
   NCCL call while rank 0 runs k-means.

Encoding, residual compression, the inverted file and the search are the official code.

### Commands

```bash
export BITCORE_DATA=$DATA; M=$DATA/maxsim; E=$M/enc/msmarco_full; PY=${PY:-python3}
# 1. encode the full collection (see DATA.md), then the reference searches and their checks
$PY apps/maxsim/encode_full.py tokenize --out $E --workers 160
for k in 0 1 2 3 4 5; do CUDA_VISIBLE_DEVICES=$k $PY apps/maxsim/encode_full.py encode --out $E --shard $k --nshards 6 & done; wait
CUDA_VISIBLE_DEVICES=0 $PY apps/maxsim/encode_full.py queries --out $E
for k in 0 1 2 3 4 5; do CUDA_VISIBLE_DEVICES=$k $PY apps/maxsim/full_search.py search --kind binary --impl torch --shard $k --nshards 6 & done; wait
$PY apps/maxsim/full_search.py merge --kind binary --impl torch --nshards 6        # -> $E/results/ref_binary_top1000.bin
for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$k $PY apps/maxsim/full_search.py search --kind float --impl torch --shard $k --nshards 4 & done; wait
$PY apps/maxsim/full_search.py merge --kind float --impl torch --nshards 4
for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$k $PY apps/maxsim/full_search.py rerank_part --shard $k --nshards 4 & done; wait
$PY apps/maxsim/full_search.py evaluate --nshards 4
$PY apps/maxsim/verify_full.py --nq 300 --ndocs 3000
# 2. single-GPU streamed baselines
CUDA_VISIBLE_DEVICES=0 $PY apps/maxsim/full_search.py search --kind float  --impl triton --stream --tok_budget 4194304 --tag _stream1gpu
CUDA_VISIBLE_DEVICES=0 $PY apps/maxsim/full_search.py search --kind float  --impl torch  --stream --tag _stream1gpu
CUDA_VISIBLE_DEVICES=0 $PY apps/maxsim/full_search.py search --kind binary --impl triton --stream --tok_budget 4194304 --tag _stream1gpu
# 3. the engine: binary stage vs the reference, k' sweep with re-rank, batch-size sweep (appends to results/maxsim_full_bitcore.csv)
apps/maxsim/run_full.sh 0 g1
apps/maxsim/run_full.sh 0,1,2,3,4,5 g6
$PY apps/maxsim/eval_full.py $E $E/results/bitcore_rr_kp100_g6.bin 100 rr
# one invocation by hand: binary top-100, float re-rank, one query at a time on the first 512 queries
$BUILD/maxsim2 $E gpus=0 k=100 kprime=100 kout=100 batch=1 nq=512
# 4. CPU baseline and query-encoding time
OMP_NUM_THREADS=104 OMP_PROC_BIND=spread OMP_PLACES=cores $BUILD/cpu_maxsim $E 200
$PY apps/maxsim/time_qenc.py $E $M/raw/msmarco/queries.dev.small.tsv
# 5. PLAID (separate virtualenv with colbert-ai 0.2.22; see "How PLAID was run")
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 $PY apps/maxsim/plaid_full.py index --nranks 6
CUDA_VISIBLE_DEVICES=0 $PY apps/maxsim/plaid_full.py search --k 1000        # [--ncells 8 --cst 0.3 --ndocs 16384] [--all] [--tag X]
# 6. collect the baseline rows and draw the figure
$PY apps/maxsim/full_csv.py && $PY apps/maxsim/plot_full.py
```

`maxsim2` options:

```
maxsim2 enc_dir [key=value ...]
  enc_dir         doc_bits.bin + doc_ntok.u8 + q_bits.bin (formats in DATA.md); for the re-rank also doc_emb.f16, q_emb.f16
  k=1000          binary top-k per query        kprime=K'  re-rank the K' best binary candidates (K' <= k)   kout=K  results kept
  batch=0         queries per batch (0 = all)   nq=N       use only the first N queries
  gpus=0          comma-separated GPU list      reps=2     timed repetitions (best is reported)
  check=Q         CPU brute force for Q queries, compare the binary top-k element-exactly
  ref=FILE refq=Q compare with a reference top-1000 file      out=FILE / outrr=FILE  write binary / re-ranked results
  csv=FILE        append one summary row        fixed=1    pad every document to 128 slots (the maxsim.cu layout)
```

## 2M-passage subset, fixed-slot prototype (`maxsim`)

These are the earlier measurements with `maxsim` (128 token slots per document, binary stage only) on a subset of MS
MARCO. The subset contains every dev.small-relevant passage but only 22.6% of the distractors, so its absolute quality
numbers are far above full-collection values; only comparisons between methods on the same subset are meaningful.
No PLAID run exists for the subset.

### Data (subset)

- Model: ColBERTv2 checkpoint `colbert-ir/colbertv2.0` (MIT license per the model card).
- Corpus: MS MARCO passage ranking. **MS MARCO is licensed for non-commercial research purposes only**; do not
  redistribute derived embeddings outside that use. Sanity sets: BEIR SciFact (CC BY 4.0 / ODC-By 1.0) and FiQA-2018
  (no license stated; treat as research-only).
- `msmarco_2m` subset: passages with pid 0..1,999,999 plus the 7,011 dev.small-relevant passages with pid >= 2,000,000
  = **2,007,011 documents**, 132,215,329 tokens (mean 65.9 per document). All 6,980 dev.small queries are used.
- `doc_maxlen = 128` tokens (ColBERTv2 uses 180 for MS MARCO and 300 for BEIR), because `maxsim` stores one document
  per 128-token tile (the full-collection runs with `maxsim2` use 180). On SciFact this costs about 0.09 nDCG@10 and on FiQA about 0.04 (float MaxSim at doc_maxlen 128 vs
  300, `results/maxsim_baselines.csv`); MS MARCO passages are short, so few are truncated.

Downloads, encoder details, file formats and the exact encoding commands are in **[DATA.md](DATA.md)**. The codes for
the subset take 8.2 GB on disk (and on the GPU); the fp16 token embeddings (for the float baselines and the re-rank)
34 GB.

### Commands for the subset runs

```bash
M=$DATA/maxsim/enc/msmarco_2m
PY=${PY:-python3}
# float and binary baselines (torch and Triton); 'binary' also writes the reference results/ref_binary_top1000.bin
$PY apps/maxsim/baselines.py float  --enc $M --qbatch 256
$PY apps/maxsim/baselines.py binary --enc $M --qbatch 256
$PY apps/maxsim/baselines.py float  --enc $M --impl triton --bucket pow2 --tok_budget 4194304 --tag _triton
$PY apps/maxsim/baselines.py binary --enc $M --impl triton --bucket pow2 --tok_budget 4194304 --tag _triton
$PY apps/maxsim/baselines.py rerank --enc $M                  # binary top-k' -> float re-rank, needs binary_top1000.npz
$PY apps/maxsim/verify.py --enc $M --nq 200 --ndocs 2000       # numpy popcount check of the reference
# the 1-bit tensor-core kernel, checked against the reference for all 6,980 queries
$BUILD/maxsim $M/doc_codes.bin 2007011 $M/q_codes.bin 6980 k=1000 ref=$M/results/ref_binary_top1000.bin refq=6980 csv=results/maxsim_bitcore.csv
$BUILD/maxsim $M/doc_codes.bin 2007011 $M/q_codes.bin 6980 k=100  ref=$M/results/ref_binary_top1000.bin refq=6980 csv=results/maxsim_bitcore.csv
$BUILD/maxsim $M/doc_codes.bin 2007011 $M/q_codes.bin 6980 k=10   ref=$M/results/ref_binary_top1000.bin refq=6980 csv=results/maxsim_bitcore.csv
$BUILD/maxsim $M/doc_codes.bin 2007011 $M/q_codes.bin 6980 k=100 batch=64 ref=$M/results/ref_binary_top1000.bin refq=6980 csv=results/maxsim_bitcore.csv
$BUILD/maxsim $M/doc_codes.bin 2007011 $M/q_codes.bin 6980 k=100 batch=2  ref=$M/results/ref_binary_top1000.bin refq=6980 csv=results/maxsim_bitcore.csv
```

The same `baselines.py` commands with `--enc $DATA/maxsim/enc/scifact` or `.../fiqa` give the BEIR sanity rows. A
successful `maxsim` run against the reference prints `check vs reference file: 6980 queries x top-1000: 0 doc
mismatches, 0 score mismatches -> EXACT` and writes `1` in the last (`exact`) column of the CSV row.

### `maxsim` options

```
maxsim doc_codes.bin|synth Ndocs q_codes.bin|synth Nq [key=value ...]
  doc_codes.bin   Ndocs x 128 slots x 32 bytes ([b, ~b] per token, unused slots zero; format in DATA.md)
  q_codes.bin     Nq x 32 tokens x 32 bytes
  k=1000          top-k per query
  batch=Nq        queries per batch (must be even)
  gpu=0  reps=3   GPU index; timed repetitions (best is reported, after one warm-up pass)
  check=Q         CPU brute force for the first Q queries, compare top-k element-exactly
  ref=FILE refq=Q compare with a reference top-1000 file (Nq x 1000 x (int32 row, int32 score)) for the first Q queries
  out=top.bin     write the results     csv=file.csv  append one summary row     LG=8  kernel parameter
```


### Measured results (2M-passage subset)

Hardware: 1x NVIDIA H100 80GB HBM3 per run, CUDA 12.4 (torch 2.5.1+cu124 for the baselines). Measured 2026-12-06.
All 6,980 MS MARCO dev.small queries; corpus already resident in GPU memory; query encoding not included.

**Engine** (`results/maxsim_bitcore.csv`): 2,007,011 documents x 6,980 queries, 32 x 128 token slots, K = 256 bits.

| k | batch | time for 6,980 queries | queries/s | bit-MAC/s | top-k identical to the reference |
|---|---|---|---|---|---|
| 1000 | 6980 | 4.181 s | 1,669 | 3.51e15 | yes (all 6,980 queries) |
| 100 | 6980 | 4.134 s | 1,689 | 3.55e15 | yes |
| 10 | 6980 | 4.120 s | 1,694 | 3.57e15 | yes |
| 100 | 64 | 4.184 s | 1,668 | 3.51e15 | yes |
| 100 | 2 | 9.433 s | 740 | 1.56e15 | yes |

At about 1,690 queries/s the engine computes 3.4e9 query-document scores per second. "Identical" means the document rows
and scores of the top-k equal those of `ref_binary_top1000.bin`, which was produced by the torch +-1-fp16 path; the
independent Triton +-1 path gave a byte-identical file, and `verify.py` re-computes the scores with numpy popcount on the
raw codes for the first 200 queries.

**Quality and baselines on the same subset** (`results/maxsim_baselines.csv`; baseline q/s on the same H100)

| method | MRR@10 | nDCG@10 | R@100 | R@1000 | q/s (1 GPU) |
|---|---|---|---|---|---|
| float exhaustive MaxSim, torch (cuBLAS fp16 + amax, 256 q/batch) | 0.6584 | 0.7002 | 0.9678 | 0.9928 | 39.9 |
| float exhaustive MaxSim, Triton fused (fp16 tensor core, 256 q/batch) | 0.6584 | 0.7001 | 0.9678 | 0.9928 | 177.1 |
| binary MaxSim, torch +-1 fp16 (exact) | 0.6318 | 0.6760 | 0.9618 | 0.9920 | 39.2 |
| binary MaxSim, Triton fused +-1 fp16 (exact, identical top-1000) | 0.6318 | 0.6760 | 0.9618 | 0.9920 | 163.9 |
| **binary MaxSim, 1-bit tensor core (`maxsim`, this app)** | 0.6318 | 0.6760 | 0.9618 | 0.9920 | **1,669** (k=1000) |
| binary top-10 -> float re-rank | 0.6551 | 0.6935 | 0.8285 | - | re-rank stage only: 929 k |
| binary top-20 -> float re-rank | 0.6576 | 0.6988 | 0.8867 | - | 517 k |
| binary top-50 -> float re-rank | 0.6582 | 0.6998 | 0.9372 | - | 211 k |
| **binary top-100 -> float re-rank** | **0.6584** | 0.7001 | 0.9618 | - | 106 k |
| binary top-200 -> float re-rank | 0.6584 | 0.7002 | 0.9666 | 0.9755* | 53 k |
| binary top-1000 -> float re-rank | 0.6584 | 0.7002 | 0.9678 | 0.9920 | 10.7 k |

\* R@1000 for k' < 1000 is capped by k' (only k' documents are returned). The quality of the engine row is that of the
binary torch/Triton rows, since its top-1000 is identical. The re-rank q/s column is the float re-rank stage alone
(torch gather + bmm), so the end-to-end rate of "binary top-100 + re-rank" is limited by the binary search.

So on this subset, on the same GPU, the 1-bit kernel (about 1,690 q/s) is 9.5x faster than the fused FP16 Triton float
kernel (177.1 q/s), 10x faster than the same Triton kernel on +-1 vectors (163.9 q/s) and about 42x faster than the
PyTorch implementations (39-40 q/s). Binary-only scoring loses 0.027 MRR@10 against float; re-ranking
the binary top-100 with the float embeddings gives the float MRR@10 (0.6584).

Sanity sets (doc_maxlen 128, `results/maxsim_baselines.csv`): SciFact nDCG@10 float 0.606, binary 0.611, binary top-100
-> re-rank 0.606; FiQA float 0.319, binary 0.305, binary top-100 -> re-rank 0.319. (BEIR q/s values are not meaningful:
the corpora are tiny and launch-bound.)

Baseline details:
- *float, torch*: documents grouped into length buckets (multiple of 8; padding = cyclic repeat of the document's own
  tokens, so the max is exact; 1.053x padding). Per query batch (256 queries) x document chunk (2^19 tokens): one fp16
  cuBLAS GEMM -> `amax` over document tokens -> fp32 sum over the 32 query tokens -> running `topk(1000)`. The
  similarity matrix goes through HBM, so this path is memory-bound.
- *float, Triton*: `maxsim_triton.py`, tensor-core `tl.dot` with the per-document max and per-query sum in the epilogue;
  the similarity matrix never touches HBM. Needs power-of-two bucket lengths (16/32/64/128, 1.343x padding). Tuned over
  block sizes, tiles per program, warps and stages; about 258 TFLOP/s on the padded work (from the tuning logs, which are
  not included). This is the "serious FP16 tensor-core" baseline.
- *binary, torch / Triton*: the same pipelines on +-1 fp16 vectors unpacked from `doc_codes.bin` (dot of +-1 vectors =
  128 - 2 Hamming, exact in fp16 with fp32 accumulation); this is what a GPU without a 1-bit tensor core would do.
- Timing: wall clock of the search loop after a warm-up, `torch.cuda.synchronize()` around it. The host CPUs were heavily
  loaded by other jobs during the baseline runs, which inflates Python and launch overheads.

## Related work

Binary late interaction and exhaustive GPU MaxSim both exist already; details and links are in
[docs/maxsim_prior_work.md](../../docs/maxsim_prior_work.md).

- **colsearch** (formerly voyager-index, open source, 2026): a fused MaxSim kernel on H100 binary tensor cores using
  warp-level `mma.sync ... b1.b1.and.popc`, with ternary document codes and 4 query bit-planes; its published
  benchmarks go up to about 0.52M documents. This is the closest prior work.
- **Bi-ColBERT** (AACL-IJCNLP 2022): post-training binarisation of ColBERT tokens with an XNOR-popcount MaxSim, used for
  re-ranking on the CPU.
- **Milvus** ships a `MAX_SIM_HAMMING` metric for binary multi-vectors; **Vespa** runs Hamming MaxSim on the CPU for
  ColBERT and ColPali, with a float re-rank.
- **PLAID** (CIKM 2022) and its successors prune candidates through centroids rather than scoring every document.
- Exhaustive float / INT8 GPU MaxSim kernels: Flash-MaxSim, TileMaxSim, late-interaction-kernels.

What this app adds, to our knowledge and within the search described in that document: the warpgroup `wgmma` 1-bit
path, symmetric 1-bit x 1-bit Hamming scoring, an exhaustive index-free run over the full MS MARCO collection with
quality set against the official numbers, and a same-machine PLAID comparison.

## Limitations

- **The headline is batched throughput.** One query at a time the engine is bandwidth-bound (about 7 ms to read
  20 GB of codes) and in the same latency range as PLAID, not faster by the batched factor.
- **153 GB of host memory** for the float16 vectors if the float re-rank is used; PLAID's index is 22 GB. Without the
  re-rank, quality drops to MRR@10 0.3803.
- **Recall@1000 is capped by the binary stage** (0.9792 vs 0.9844 for float exhaustive and 0.9835 for PLAID's
  highest-quality setting); k' above 1000 was not measured.
- **Multi-GPU scaling is sub-linear with the re-rank** (4.9x on 6 GPUs at k' = 100, 2.9x at k' = 1000): the host-side
  gather becomes the bottleneck. Every GPU holds its own share of the codes.
- **The PLAID baseline uses a replaced k-means** (GPU Lloyd in torch instead of faiss) and a raised timeout; it
  reproduces the published quality, but it is not a stock colbert-ai build. PLAID was limited to 8 CPU threads, while
  the engine's re-rank gather uses all host threads. Multi-GPU PLAID search was not measured.
- **The re-rank is not element-exact** against an FP16 reference (FP32 arithmetic on FP16 vectors); only the binary
  stage is.
- Documents longer than 256 token slots (ColPali-style pages with about 1,030 patches) need a cross-tile row max, which
  is not implemented.
- Exhaustive scoring grows linearly with the collection, and the codes must fit in GPU memory (20.1 GB for 8.8M
  passages on one GPU).
- The 2M-subset numbers further down contain every relevant passage but only 22.6% of the distractors: their absolute
  MRR@10 (0.66) is not comparable with full-collection values, and that subset used `doc_maxlen = 128`.
- Measured on one machine, one checkpoint and one collection (MS MARCO passages, dev.small).
