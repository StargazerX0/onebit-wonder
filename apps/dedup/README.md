# dedup: exact near-duplicate image search

Finds every pair of near-duplicate images in a set of 9,151,755 photos: each image gets a 256-bit perceptual hash
(pHash), and **all** 4.19e13 pairs are compared exactly on the H100's 1-bit tensor core (one GPU, 6.07 s). The exact
pair list is then turned into duplicate groups, audited by eye, and compared against classic LSH baselines. The
de-duplicated photo set is the gallery source of [`apps/mosaic`](../mosaic/README.md).

## How the problem becomes AND + popcount

- **pHash-256** ([`phash.cpp`](phash.cpp)): 32x32 RGB thumbnail -> gray (0.299 R + 0.587 G + 0.114 B) -> 2-D DCT-II
  -> the low-frequency 16x16 block (256 coefficients) -> bit = coefficient > median of the 255 AC coefficients
  (the DC coefficient gets bit 0). Bit k = coefficient (u = k/16, v = k%16), stored LSB-first, 32 bytes per image.
  - 256 bits = exactly one BGMMA k256 chunk (no padding). 64-bit hashes collide too often at 1e7 images.
  - The 16x16 low-frequency block is insensitive to brightness/contrast changes and mild recompression.
  - Median thresholding gives every hash popcount 127 (rarely 126 or 125 because of ties), so the per-tile
    popcount bounds of the engine are tight for free.
- **Exact all-pairs join**: `allpairs` ([`apps/allpairs/allpairs.cu`](../allpairs/allpairs.cu)) with `k=256 ham=T`
  computes c = popcount(a AND b) for every pair with `wgmma ... b1.b1.and.popc` and keeps the pair if
  Hamming = |a| + |b| - 2c <= T (an integer inequality in the fused epilogue). Its output is the complete list of
  pairs with Hamming <= T; there is no candidate generation and no recall loss.

## Files

| file | what |
|---|---|
| `phash.cpp` | pHash-256 of a (n,32,32,3) uint8 `.npy` (`$BUILD/phash`) |
| `cluster.py` | duplicate groups (connected components at Hamming <= T) + keep mask |
| `apply_keep.py` | writes the kept rows of an image `.npy` (and URL list) to a new file |
| `band_sheets.py` | contact sheets of random pairs per Hamming band (for choosing T) |
| `group_sheets.py`, `sheetlib.py` | unbiased random-group audit sheets + index |
| `lsh_baseline.cpp` | bit-sampling multi-table LSH baseline, CPU, OpenMP (`$BUILD/lsh_baseline`) |
| `faiss_multihash.py` | third-party baseline: FAISS `IndexBinaryMultiHash` self range search |
| `bruteforce_pairs.cpp` | exact tiled O(N^2) CPU join, an independent check of the GPU pair list (`$BUILD/bruteforce_pairs`) |
| `rebuild_snapshot.py` | re-creates an intermediate download snapshot exactly (see "Use a frozen image file") |
| `run_dedup.sh` | the whole pipeline: pHash -> all-pairs -> histogram -> sheets -> groups -> keep mask |
| `run_lsh_sweep.sh` | LSH (and optionally FAISS) sweep over tables L x bits b, appends to a CSV |
| `samples/` | the audit record of the measured run: sampled group ids and index (see "Manual audit"); the image contact sheets are not distributed |

## Build

```bash
make            # at the repository root; binaries go to $BUILD (default build/)
export BUILD=$PWD/build
```
The Python tools need numpy and Pillow (`faiss_multihash.py` also needs faiss-cpu).

## Quick run on synthetic data (no download)

`gen_synth_mosaic` (from `apps/mosaic`) writes smooth random 32x32 images; the last 1% are planted near-duplicates
of random earlier images (1/4 exact copies, the rest with a brightness gain/offset and pixel noise), listed in
`img_planted.txt`. `verify=1` makes `allpairs` recompute all pairs on the CPU and compare the complete hit lists.

```bash
mkdir -p synth
$BUILD/gen_synth_mosaic synth/img 200000 0.01 1                         # (skip if made for apps/mosaic)
$BUILD/phash synth/img.npy synth/phash.bin
$BUILD/allpairs synth/phash.bin 200000 k=256 ham=40 verify=1 out=synth/pairs.bin
$BUILD/gen_synth_mosaic check synth/img_planted.txt synth/pairs.bin 40    # planted pairs found?
python3 apps/dedup/cluster.py synth/pairs.bin 200000 40 synth/T40           # optional (numpy): groups + keep mask
$BUILD/bruteforce_pairs synth/phash.bin 200000 40 16 synth/bf.bin synth/pairs.bin   # optional: independent CPU join
```

Output on one H100 (synthetic-data output, shown to check that everything works; it is **not** a benchmark):

```
wrote 200000 hashes to synth/phash.bin
loaded 200000 x 256-bit fingerprints (mean popcount 127.0, min 127, max 127), sorted + packed in 0.1 s
ALL-PAIRS: N=200000 K=256 Hamming<=40 (num=4 den=5)  GPUs=1  time 0.007 s  pairs 2.0000e+10  -> 2.7547e+12 pairs/s (2.7547e+12 per GPU)  hits=2010  stored=2010  overflowed_chunks=0
hit histogram (Hamming distance : count): 0:588 1:0 2:394 3:0 4:438 5:0 6:286 7:0 8:132 9:0 10:73 11:0 12:40 13:0 14:21 15:0 16:17 17:0 18:8 19:0 20:5 21:0 22:2 23:0 24:3 25:0 26:2 27:0 28:1 29:0 30:0 31:0 32:0 33:0 34:0 35:0 36:0 37:0 38:0 39:0 40:0
VERIFY (CPU brute force, 1.1 s, 1.868e+10 pairs/s on 208 threads): reference hits 2010, GPU hits 2010 -> IDENTICAL
planted pairs: 2000, found with hamming <= 40: 2000 (100.00%)
pairs listed with hamming <= 40: 2010, of which inside a planted group: 2010, not explained by the planted groups: 0
N=200000 T=40 pairs_used=2010 (file 2010, outside N 0)
groups=1990 images_in_groups=3990 removed_by_keep=2000 (1.000% of N)
group size histogram: 2:1980, 3:10
largest groups: g207(size 3, row 20163), g220(size 3, row 20810), g341(size 3, row 32922), g795(size 3, row 79040), g865(size 3, row 86755), g1011(size 3, row 101076), g1348(size 3, row 132940), g1551(size 3, row 151435), g1674(size 3, row 164195), g1898(size 3, row 186995)
wrote synth/T40_groups.npy, synth/T40_keep.npy, synth/T40_stats.json  (0.01 s)
N=200000 T=40 pairs=2010 seconds=1.6
truth(d<=T)=2010  missing_from_truth=0  in_truth_but_not_found=0  wrong_distance=0
```
The 10 extra pairs are between two planted copies of the same source image (hence the 10 groups of size 3). At this
size the GPU time is dominated by launch overhead; the "num=4 den=5" in the `allpairs` line is the unused Tanimoto
default. The whole pipeline also runs on the synthetic set, e.g.
`DATA=synth/data RESULTS=synth/results SAMPLES=synth/samples apps/dedup/run_dedup.sh synth/img.npy 200000 40 0 synth`
(set `RESULTS` and `SAMPLES`, otherwise it writes into `results/` and `apps/dedup/samples/`).

## Real data

The images are the Megalith-10m photos downloaded for the mosaic gallery: `$DATA/base32_full.npy`, shape
(9151755, 32, 32, 3) uint8, with row-aligned Flickr photo page URLs in `base32_full_urls.txt`. Sources, licenses (the
link list is MIT; the photos are Flickr photos marked public domain / CC0 / US government work / no known copyright
restrictions) and the exact download commands are in [`apps/mosaic/DATA.md`](../mosaic/DATA.md).

### Use a frozen image file

`apps/mosaic/prepare_gallery.py extend` rewrites `base32_full.npy` snapshots while it is still downloading, and those
snapshots are **not append-only**: it concatenates `base32.npy` with the finished chunks in chunk-index order, chunks
finish out of order, so a later snapshot inserts chunks that were missing earlier into the middle of the file and
every row after the first gap moves. Hashes or pairs computed on one snapshot then point at different images in the
next one, which shows up as visibly false "duplicates" (different images at d=0). Therefore:

- hash and draw from the same frozen file (the final one, or a copy);
- give `--hashes` to the sheet tools: they re-hash every image they show (a numpy port of `phash.cpp`) and refuse to
  write sheets if the images are not row-aligned with the hashes;
- an intermediate snapshot can be re-created exactly with
  `python3 apps/dedup/rebuild_snapshot.py $DATA <N> $DATA/dedup/base32_snapshot<N>.npy`
  (needs `base32.npy`, `base32_urls.txt` and the chunk files in `$DATA/chunks_full/`; verify by re-hashing).

The Flickr page URLs (`https://www.flickr.com/photos/<user>/<id>`) do not contain the server/secret, so the image URL
cannot be rebuilt from them; the sheets use the 32x32 thumbnails, and the page URLs go into the group index
(`--urls`), where a person can click them.

## Commands for the measured run

```bash
export DATA=/path/to/data BUILD=$PWD/build
# pHash -> all-pairs (<=64 list + timed <=40 run) -> histogram -> band sheets -> groups at T=40 -> 50 random group sheets
apps/dedup/run_dedup.sh $DATA/base32_full.npy 9151755 40 0 full
# de-duplicated photo set for the mosaic gallery
python3 apps/dedup/apply_keep.py $DATA/base32_full.npy $DATA/dedup/full_T40_keep.npy $DATA/base32_clean.npy \
        --urls $DATA/base32_full_urls.txt
# LSH baseline sweep (CPU, 64 threads), truth = the exact pair list
LS="1 2 4 8 16 32 64 128" BS="20 24 28 32" apps/dedup/run_lsh_sweep.sh $DATA/dedup/phash_full.bin 9151755 40 \
        $DATA/dedup/pairs_full.bin 64 results/dedup_lsh.csv
```
`run_dedup.sh` writes into `results/`: `dedup_allpairs.csv`, `dedup_allpairs_full_ham64.txt`,
`dedup_allpairs_full_ham40.txt`, `dedup_hist_full.txt`, `dedup_groups_full_T40.txt`/`.json`; into
`apps/dedup/samples/`: `bands_full/band_LO_HI.png` and `groups_T40_*`; into `$DATA/dedup/`: `phash_full.bin`,
`pairs_full.bin`, `full_T40_{groups,keep}.npy`, `full_T40_stats.json`.

Expected output: the timed join prints (`results/dedup_allpairs_full_ham40.txt`)
```
loaded 9151755 x 256-bit fingerprints (mean popcount 127.0, min 125, max 127), sorted + packed in 0.6 s
ALL-PAIRS: N=9151755 K=256 Hamming<=40 (num=4 den=5)  GPUs=1  time 6.100 s  pairs 4.1877e+13  -> 6.8648e+12 pairs/s (6.8648e+12 per GPU)  hits=311549  stored=311549  overflowed_chunks=0
...
SAMPLE CHECK: 1000000 random pairs re-computed on CPU (0 of them hits): 0 disagreements; 311549 stored hits re-computed: 0 wrong -> OK
```
and the grouping step prints (`results/dedup_groups_full_T40.txt`)
```
N=9151755 T=40 pairs_used=311549 (file 736437, outside N 0)
groups=153542 images_in_groups=356483 removed_by_keep=202941 (2.218% of N)
```

## Measured results

Hardware: 1x NVIDIA H100 80GB HBM3, driver 550.90.07, CUDA 12.4; CPU baselines on the same host's Intel Xeon
Platinum 8481C (`results/hardware.txt`). Measured 2026-12-06.

### Exact join

| run | N | pairs compared | time (1 H100) | rate | pairs found | raw file |
|---|---|---|---|---|---|---|
| Hamming <= 64 (analysis list) | 9,151,755 | 4.19e13 | **6.07 s** | 6.90e12 pairs/s | 736,437 | `results/dedup_allpairs_full_ham64.txt` |
| Hamming <= 40 (the dedup threshold) | 9,151,755 | 4.19e13 | 6.10 s | 6.86e12 pairs/s | 311,549 | `results/dedup_allpairs_full_ham40.txt` |

(Both rows also in `results/dedup_allpairs.csv`.) The time does not depend on the threshold. Checks: 1e6 random
pairs recomputed on the CPU agree with membership in the hit list, and every stored hit's distance is recomputed:
0 disagreements, 0 wrong. Hash popcounts are 125-127; all distances are even.

### Choosing the threshold

Distance histogram (`results/dedup_hist_full.txt`): d = 0-4 is a spike (identical images / re-uploads: 16,081 +
25,540 + 13,685 pairs), 6-10 is the valley (about 9.5k pairs per distance), 12-40 rises slowly (10.6k -> 18.8k),
and from 44 on it rises faster (46: 21.5k, 52: 28.3k, 58: 41.6k, 64: 70.6k): the tail of unrelated images that
happen to be close. Contact sheets of 24 random pairs per band (`samples/bands_full/band_LO_HI.png`, bands 0-4, 6-12,
14-20, 22-28, 30-36, 38-44, 46-52, 54-64) show near-duplicates almost everywhere up to 44; from 46-52 on, false
matches between low-texture images appear (sky with a small object, night shots), and at 54-64 about a quarter of
the shown pairs are false matches. Grayscale and colour copies of the same photo are matched. T = 40, just before
the knee, is used. (On the 2M development snapshot, 76-98% of the pairs in each band, depending on the band, came
from the same Flickr user: bursts and repeated uploads. Development observation, not in `results/`.)

### Duplicate groups at T = 40

`results/dedup_groups_full_T40.txt` / `.json`: 311,549 pairs -> **153,542 groups** covering 356,483 images (3.9%).
Keeping one image per group removes **202,941 images (2.22%)**: 9,151,755 -> 8,948,814. Group sizes: 2: 128,962;
3: 15,299; 4: 4,054; 5: 2,311; 6-10: 2,579; 11-50: 323; > 50: 14 (largest 668, 299, 169).

Groups are connected components (single linkage) of the pair graph, computed by `cluster.py` with vectorised
min-label hooking + pointer jumping in numpy (1.31 s here).

### Manual audit

> The contact-sheet images (`groups_T40_sheet*.png`, `bands_full/band_*.png`) are **not included in this repository**:
> they show thumbnails of third-party photographs, some of identifiable people. The sampled group ids
> (`samples/groups_T40_sampled.txt`) and the index (`samples/groups_T40_index.md`) are included, and `run_dedup.sh`
> regenerates the sheets from the dataset.

`samples/groups_T40_sheet1.png` ... `groups_T40_sheet5.png` with `samples/groups_T40_index.md` and the draw order
in `samples/groups_T40_sampled.txt`: 50 groups drawn **uniformly at random** among all 153,542 groups (numpy
`default_rng(5)`, no filtering), one group per row, up to 8 members, each labelled with its row id and its exact
Hamming distance to the first (kept) member. Every group was inspected by eye: **50 of 50 are true near-duplicates**.
About half are the same photo re-uploaded, re-coloured, converted to black and white or cropped (e.g. groups 79101,
96740, 36001); the rest are adjacent frames of a burst from the same camera position (e.g. 43870, 129609, 104282).
No group of different scenes was found. (The "verdict" column of the generated index was left empty.)

What this shows and what it does not:
- 50/50 gives a 95% lower confidence bound of about 94% on the fraction of groups that are true near-duplicates.
- Sampling is uniform over **groups**, so almost all sampled groups have 2-3 members. The few large groups are
  **chains** built by single linkage over burst series (668, 299, 169 members): every edge is a near-duplicate pair,
  but two members far apart in the chain can be further than T from each other and may not look alike. The index
  lists the min/max pairwise distance known within each group.
- It does not measure recall at T = 40 against human judgement (pairs above 40 that a person would call duplicates).

### Comparison with LSH

Truth = the exact pair list at Hamming <= 40 (311,549 pairs). Baseline: [`lsh_baseline.cpp`](lsh_baseline.cpp),
classic bit-sampling multi-table LSH, 64 threads, with parallel radix-sort bucketing and exact AVX-512 popcount
verification of every candidate; L = tables, b = sampled bits per table. All 32 configurations (L = 1..128,
b = 20/24/28/32) are in `results/dedup_lsh.csv` (rows with N = 9151755).

| method | config | recall | time | candidates verified |
|---|---|---|---|---|
| **engine, 1 H100, exact** | all 4.19e13 pairs | **1.0000** | **6.07 s** | - |
| LSH, 64 threads | L=1, b=20 | 0.296 | 0.27 s | 4.1e7 |
| LSH | L=8, b=20 | 0.681 | 0.71 s | 3.4e8 |
| LSH | L=16, b=20 | 0.817 | 1.30 s | 6.7e8 |
| LSH | L=32, b=20 | 0.924 | 2.40 s | 1.3e9 |
| LSH | L=64, b=20 | 0.978 | 4.08 s | 2.7e9 |
| LSH | L=128, b=20 | 0.9977 | 8.68 s | 5.4e9 |
| LSH | L=128, b=32 | 0.845 | 6.11 s | 9.5e6 |

**LSH is competitive here.** Near-duplicate search at a high similarity is the problem LSH is best at: 64 CPU threads
reach 92% recall in 2.4 s. Only near 100% recall does it become slower than the engine: 99.8% needs 128 tables and
8.7 s, versus 6.07 s for the exact answer. The engine's advantages are that it is exact, has no parameters to tune,
and its time does not depend on the threshold (6.07 s at T = 64, 6.10 s at T = 40), whereas the number of LSH
tables needed grows quickly as the threshold gets looser. It is not faster at every recall level.

The LSH timings were taken while the machine was running other jobs (load about 140-170 on a 208-thread host), so
they are somewhat pessimistic; treat them as correct in magnitude, not to the last digit.

**FAISS** (`faiss_multihash.py`, `IndexBinaryMultiHash`) was only run on a 2,018,632-image development snapshot
(`results/dedup_lsh_faiss.csv`), not on the full set. There, at T = 16, it needs 1.5 s for 0.957 recall (L=4,
b=16) and 11.3 s for 1.000 (L=16, b=16), mostly in its single-threaded `add`; our LSH on the same snapshot
(`results/dedup_lsh.csv`, rows with N = 2018632) needs 0.14 s for 0.9998 (L=16, b=16).

### Independent check of the pair list

On the development snapshot (N = 2,018,632, Hamming <= 64), `bruteforce_pairs` (exact tiled CPU join, 64 threads,
52 s) found exactly the 35,159 pairs of the GPU pair list: 0 missing, 0 extra, 0 wrong distances (development log;
not included in `results/`).

## Tool details

File formats:

| file | format |
|---|---|
| images `*.npy` | uint8 `(N_total,32,32,3)`; only rows < N are touched, through `mmap_mode='r'` |
| hashes `*.bin` | N x 32 bytes from `phash`; bit k at byte k/8, bit k%8; the DC bit (k=0) is always 0 |
| pairs `*.bin` | 12-byte little-endian records `{uint32 i, uint32 j, int32 hamming}`, i<j; tools ignore pairs with a row >= N |
| `<prefix>_groups.npy` | int32[N]; -1 = singleton, otherwise groups numbered 0.. in increasing order of their smallest row |
| `<prefix>_keep.npy` | bool[N]; True for singletons and for the smallest row of each group |
| `<prefix>_stats.json` | groups, images in groups, images removed, pairs used, size histogram, 20 largest groups |
| `dedup_lsh.csv`, `dedup_lsh_faiss.csv` | `N,T,L,b,threads,seconds,candidates,found,truth,recall`, one row per run |

- `band_sheets.py <pairs.bin> <images.npy> <N> [--outdir] [--bands 0-4,6-12,...] [--per-band 24] [--seed 0] [--hashes]`:
  24 random pairs (seed 0) per Hamming band, one PNG per band; each cell shows both thumbnails at 96x96 (LANCZOS)
  with the distance and both row ids, 6 cells per row, sorted by distance.
- `cluster.py <pairs.bin> <N> <T> <out_prefix>`: union-find on the pairs with d <= T; writes `_groups.npy`,
  `_keep.npy`, `_stats.json` and prints the stats. (On development data its output matched a plain Python
  union-find exactly.)
- `group_sheets.py <groups.npy> <pairs.bin> <images.npy> <N> <T> <seed> [count=50] [outdir] [--hashes] [--urls]`:
  draws `count` groups uniformly without replacement and writes `groups_T{T}_sampled.txt` (draw order),
  `groups_T{T}_sheet{k}.png` (10 groups per sheet, smallest row id first = the kept member) and
  `groups_T{T}_index.md` (size, sheet, min/max pairwise d known from the pairs file, shown rows, an empty verdict
  column, photo-page links with `--urls`). With `--hashes`, d to the first member is exact; without it, d comes from
  the pairs file and shows ">64" if the pair is not in the file.
- `lsh_baseline <hashes.bin> <N> <T> <L> <b> <threads> <truth_pairs.bin> [seed=1] [cap=0] [out_pairs.bin]`: per
  table, draws b distinct bit positions out of 1..255 (`mt19937_64(seed*1000003+l)`; bit 0 is constant), builds the
  b-bit keys, radix-sorts them in parallel (8-bit LSD passes) into buckets, permutes the hashes into bucket order so
  verification reads memory sequentially, and verifies every pair inside every bucket exactly (4 x popcnt,
  auto-vectorised with AVX-512, about 0.8 G pairs/s per thread). `seconds` = all tables (bucketing, verification,
  final dedup), excluding loading the hash file; `candidates` = pairs verified summed over tables (a pair found by
  several tables counts several times); `found` = unique true pairs found; `recall` = found / truth. It also prints
  `found_not_in_truth`, a consistency check on the truth (0 in every run). Huge buckets: by default (`cap=0`)
  nothing is capped, so the baseline keeps exact LSH semantics; buckets with more than 2^20 internal pairs are split
  into row ranges so all threads share the quadratic work. With `cap>0`, a bucket larger than cap is sub-bucketed
  by 8 more random bits until it is at most cap; this bounds the cost but can lose pairs.
- `faiss_multihash.py <hashes.bin> <N> <T> <L> <b> <threads> <truth.bin> [--seed] [--no-permute] [--csv]`: `add`
  followed by a `range_search` self-join with radius T+1 (FAISS keeps d < radius), reporting the same columns
  (candidates = FAISS's `ndis` counter). FAISS hashes **consecutive** bit blocks, so L*b <= 256; because pHash bits
  are ordered by frequency, the codes first go through one fixed random bit permutation (`--no-permute` turns this
  off). FAISS candidates are not directly comparable to ours: it counts each query matching itself and sees each
  pair from both ends.
- `bruteforce_pairs <hashes.bin> <N> <T> <threads> <out_pairs.bin> [truth_pairs.bin]`: exact tiled CPU join; with a
  truth file it reports missing / extra / wrong-distance pairs.

Notes from the LSH sweeps: at N = 2M the LSH time is mostly a fixed per-table cost (keys, radix sort, bucket scan,
permutation), and verification is cheap. Candidates grow roughly as N^2 / 2^b, so the best b grows with N (16 at
2M; at 9.15M, b = 20 is the best of the swept b = 20..32). Very small buckets (b=20 at 2M: about 600k tiny buckets per table) cost more
to schedule than to verify, which is why b=20 can be slower than b=24 at 2M.

## Limitations

- LSH is competitive: 92% recall in 2.4 s on 64 CPU threads versus 6.07 s for the exact join on one H100; the exact
  engine only wins near 100% recall (and when the threshold is loose). The LSH timings were taken on a loaded
  machine.
- FAISS was only measured on the 2M development snapshot, not on the full 9.15M set.
- pHash on 32x32 thumbnails finds near-duplicates in the pHash sense (re-uploads, re-colouring, mild crops, burst
  frames). It is not designed to match large crops, rotations, mirrored copies or heavy edits (not measured here),
  and at d >= 46 unrelated low-texture images start to match.
- Single-linkage groups chain: the largest groups (668, 299, 169 members) are burst series where distant members can
  differ noticeably. Keeping one image per group then removes more than strict duplicates.
- The manual audit covers 50 uniformly drawn groups (mostly of size 2-3); it says nothing about recall and little
  about the rare large groups.
- The data set is fairly clean: only 2.2% of the images are removed at T = 40.
- One GPU only for this app's measurement; the `allpairs` binary supports several GPUs (`gpus=`), with less than
  linear scaling (see `apps/allpairs`).
