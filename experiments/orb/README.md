# Experiment: exact ORB matching against a whole map (KITTI relocalization)

**Result: partly holds.** The GPU matcher returns the same top-2 distances as an exact CPU brute force and is
18–52x faster per frame, but on this protocol exactness itself adds no place-recognition quality: a CPU binary
HNSW index at about 80% descriptor recall does almost as well. See [Conclusion / limitations](#conclusion--limitations).

## Question

Relocalization and loop closure in visual SLAM usually match a query frame's ORB descriptors against a map through a
bag-of-words vocabulary (DBoW2) or an approximate index. Can the 1-bit tensor core instead match **every** query
descriptor against **every** map descriptor exactly, at a latency comparable to bag-of-words, and does that exact
matching give better place recognition?

## Method

* Map = all 256-bit ORB descriptors of frames `[0, S)`; queries = descriptors of frames `[S+gap, end)` (gap = 100).
* Each query descriptor gets its exact Hamming top-2 among all map descriptors (0.8M–7.0M per sequence) with the
  engine's top-k path (`kernels/bitcore_topk.cuh`).
* **AND+popcount mapping.** The tensor core computes `c = popc(q AND m)` (`wgmma ... b1.b1.and.popc`); Hamming
  distance is `popc(q) + popc(m) - 2c`. A 256-bit descriptor is exactly one K = 256 wgmma step. The map is sorted by
  popcount, packed into the BGMMA tile layout and uploaded once; there is no index and no training. Query frames are
  packed on the host and sent in batches (`fbatch=64` frames per launch) or one frame at a time (latency mode).
* Voting: a match with `d1 <= 50` (optionally also `d1 < ratio*d2`) gives one vote to the map frame of the
  match; the best map frame is the one with the most votes, and its vote count is the score.
* `ref=` compares the GPU result with the CPU brute-force top-2 record file: distances must be identical, indices
  are compared wherever the CPU result is not an equal-distance tie.
* No temporal consistency check and **no geometric verification** are applied, for any method.

The CPU baselines, all on the same protocol and voting:

* **(a) Bag of words** (`bow.py`, `vocab.py`, `orbcpu.cpp`): a re-implementation of the DBoW2 algorithm with the
  ORB-SLAM2 vocabulary ORBvoc.txt (k = 10, L = 6, 971,814 words, trained offline by the ORB-SLAM authors, not on
  KITTI). No maintained Python binding was usable, and the pip OpenCV build ships no C++ headers, which
  DBoW2/DBoW3/fbow need, so the algorithm was re-implemented:
  * transform: descend the tree taking the first child with the minimum Hamming distance at each level, as DBoW2
    does (verified against a pure-numpy tree walk);
  * BoW vector: TF-IDF with L1 normalisation, skipping words with idf = 0;
  * score: L1 score `1 - 0.5|v-w|_1 = sum min(v_i, w_i)` through an inverted file.
* **(b) Exact brute force** (`bf.py`, `orbcpu.cpp`): an AVX-512 VPOPCNTDQ kernel using the lane-transposed layout of
  `kernels/cpu_baseline.cpp`, with a top-2 epilogue; 9.8e10–1.0e11 descriptor pairs/s at 32 threads. All query
  frames are searched exactly (nothing extrapolated). Checked element-exactly against a scalar reference on 2000
  random query descriptors per sequence and against every single-frame latency call. FAISS `IndexBinaryFlat`
  (k = 2) on 20 frames gives identical distances and indices and is 7–13x slower, so its ms/frame comes from
  those 20 frames only.
* **(c) Approximate NN** (`ann.py`): FAISS `IndexBinaryHNSW` (M = 32, efConstruction = 40, efSearch 16–512) and
  `IndexBinaryIVF` (nlist = 4096, nprobe 1–256), k = 2, same voting. `desc_recall` is the share of query descriptors
  whose approximate d1 equals the exact d1. ANN ms/frame excludes voting (about 0.003 ms/frame).

## Files

| file | what |
|---|---|
| `orb_reloc.cu` | GPU matcher: exact top-2 vs the whole map + voting; batch and single-frame latency modes; `ref=` exactness check |
| `make_synth.py` | synthetic random-descriptor map/query files for the quick run (no download) |
| `extract_orb.py` | KITTI `image_0` -> OpenCV ORB descriptors and keypoints (flat binary files) |
| `make_protocol.py` | map/query split, ground-truth positives (4 m / 10 m) |
| `bow.py`, `vocab.py` | baseline (a): DBoW2 algorithm + ORBvoc |
| `bf.py` | baseline (b): exact CPU brute force; writes `bf_top2_SS.bin` (the `ref=` file for `orb_reloc`) |
| `ann.py` | baseline (c): FAISS binary HNSW / IVF sweeps (needs `bf_top2_SS.bin`) |
| `orbcpu.cpp`, `orbcpu.py` | CPU kernels (`liborbcpu.so`) and their ctypes wrapper |
| `common.py` | protocol loading, metrics, CSV writer |
| `eval_gpu.py` | the same metrics for the GPU matcher's per-frame output |
| `DATA.md` | data sources, licenses, file formats |

## Build

```bash
make experiments                 # from the repo root (make BUILD=/some/dir ...); orb_reloc, liborbcpu.so, ... in $BUILD
# or by hand:
nvcc -O3 -std=c++17 -arch=sm_90a -Xcompiler -fopenmp,-march=native -o $BUILD/orb_reloc experiments/orb/orb_reloc.cu
g++ -O3 -march=native -fopenmp -std=c++17 -shared -fPIC -o $BUILD/liborbcpu.so experiments/orb/orbcpu.cpp
```

* `orb_reloc` needs an H100 (sm_90a) and CUDA 12.x.
* `liborbcpu.so` needs a CPU with AVX-512 VPOPCNTDQ. `orbcpu.py` loads `$ORBCPU_SO` if set, otherwise
  `$BUILD/liborbcpu.so` (`BUILD` defaults to `<repo>/build`), and compiles it there on first import if it is missing
  or older than `orbcpu.cpp`.
* Python: `numpy` for everything; `opencv-python-headless` for `extract_orb.py`; `faiss-cpu` for `ann.py` and the
  FAISS check in `bf.py`. Measured with numpy 2.2.6, OpenCV 5.1.0, faiss-cpu 1.16.1.

## Quick run (synthetic, no download)

Random 256-bit descriptors: 300 map frames x 2000, 100 query frames that are noisy copies (8% of bits flipped, 30%
replaced) of random map frames. `--ref` also writes the exact CPU top-2 (needs `liborbcpu.so`).

```bash
export BUILD=${BUILD:-build}
python3 experiments/orb/make_synth.py /tmp/orb_synth --ref
$BUILD/orb_reloc /tmp/orb_synth/desc_synth.bin /tmp/orb_synth/frame_synth.u32 300 gap=0 \
    ref=/tmp/orb_synth/bf_top2_synth.bin out=/tmp/orb_synth/reloc.tsv latency=50
python3 experiments/orb/make_synth.py /tmp/orb_synth --check /tmp/orb_synth/reloc.tsv
```

Real output (1x H100 80GB, CUDA 12.4, shared machine, 2026-12-06; output paths replaced by the ones in the
commands):

```
map 300 frames / 600000 desc, queries 100 frames / 200000 desc -> /tmp/orb_synth
wrote CPU exact top-2 reference bf_top2_synth.bin
map: frames [0,300) = 600000 descriptors; queries: frames [300,400) = 200000 descriptors (2000 per frame); map prep (sort+pack+upload) 0.13 s, no index
search radius -1 (0 batches fell back to unbounded top-k)
throughput mode (64 frames per launch): 100 query frames, 200000 x 600000 = 1.200e+11 exact Hamming comparisons in 0.065 s (matching 0.064 s + voting 0.001 s) -> 0.655 ms per frame, 1527 frames/s, 1.876e+12 comparisons/s
latency mode (1 frame per launch, 50 frames): mean 0.993 ms, median 0.992 ms, max 1.078 ms per frame (pack + upload + exact top-2 vs 600000 map descriptors + download + voting)
check vs CPU brute-force top-2 (200000 query descriptors): 0 distance mismatches; nearest-neighbour id differs AND is not an equal-distance tie: 0 -> EXACT
100 query frames, retrieved map frame == source frame for 100
```

Uniformly random descriptors have no repeated texture, so synthetic timings do not transfer to real maps (see the
radius-limited variant below, which looked good on synthetic data and was slower on KITTI).

## Full run on KITTI

Data download, licenses and file formats: [DATA.md](DATA.md). `$DATA` is any directory with enough space
(the four sequences need about 23 GB of zip plus the derived files); the Python scripts read
`ORB_DATA` (default `$BITCORE_DATA/orb/data`, `BITCORE_DATA` defaults to `./data`).

```bash
export BITCORE_DATA=$DATA ORB_DATA=$DATA/orb/data
E=experiments/orb
# 1. data (see DATA.md for the download commands) -> $DATA/orb/raw/{kitti,poses_x,vocab}
nice -n 10 python3 $E/extract_orb.py --kitti $DATA/orb/raw/kitti --poses $DATA/orb/raw/poses_x/dataset/poses --procs 32
nice -n 10 python3 $E/make_protocol.py
# 2. CPU baselines (append to results/orb_baselines.csv; override with ORB_RESULTS=...)
nice -n 10 python3 $E/bow.py --threads 32       # (a) BoW, DBoW2 algorithm + ORBvoc (--voc $DATA/orb/raw/vocab/ORBvoc.txt)
nice -n 10 python3 $E/bf.py  --threads 32       # (b) exact brute force; writes $ORB_DATA/bf_top2_SS.bin
nice -n 10 python3 $E/ann.py --threads 32       # (c) FAISS binary HNSW / IVF sweeps (needs bf_top2_SS.bin)
# 3. GPU matcher, S per sequence = 1400 / 3500 / 1100 / 400 for 00 / 02 / 05 / 06
for x in 00:1400 02:3500 05:1100 06:400; do s=${x%:*}; S=${x#*:}
  $BUILD/orb_reloc $ORB_DATA/desc_$s.bin $ORB_DATA/frame_$s.u32 $S gap=100 \
      ref=$ORB_DATA/bf_top2_$s.bin out=$ORB_DATA/gpu_reloc_$s.tsv csv=results/orb_bitcore.csv
  python3 $E/eval_gpu.py $s $ORB_DATA/gpu_reloc_$s.tsv
done
# radius-limited top-k variant (opt-in, slower on real data): add radius=1, csv=results/orb_bitcore_radius.csv
```

## Protocol and metrics

* MAP = frames `[0, S)`; QUERIES = frames `[S+100, end)`. A query is positive if its ground-truth camera position
  (3-D) is within 4 m of some map frame.
* S is picked from the trajectory so that the revisits fall after S and the number of positives is at, or close to,
  its maximum; among equal choices the larger map is preferred. For 00, positives stay at 679 for S = 1000–1400 and
  drop to 641 at S = 1500, because the 1562–1640 revisit is partly lost.

| seq | frames | descriptors | S | map frames / desc | query frames / desc | pos (4 m) | neg | pos (10 m) | pos with heading > 90 deg |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 4541 | 9,075,457 | 1400 | 1400 / 2,798,418 | 3041 / 6,077,067 | 679 | 2362 | 768 | 0 |
| 02 | 4661 | 9,296,504 | 3500 | 3500 / 6,983,834 | 1061 / 2,112,675 | 287 | 774 | 338 | **48** |
| 05 | 2761 | 5,514,217 | 1100 | 1100 / 2,199,998 | 1561 / 3,115,005 | 435 | 1126 | 580 | 2 |
| 06 | 1101 | 2,201,234 | 400 | 400 / 799,249 | 601 / 1,201,985 | 269 | 332 | 274 | 0 |

* Each method returns one best map frame and a score per query frame.
* **R@1**: share of positive queries whose retrieved frame is within τ of the query.
* **P100**: maximum recall at 100% precision when sweeping a threshold over the score (cuts only between distinct
  scores, so tied scores are never split). **AP**: step-wise average precision.
* At τ = 10 m the positive set is redefined as queries within 10 m of the map. These extra queries are harder (lane
  offsets, side streets), so 10 m numbers can be **lower** than 4 m numbers.

## Results

Hardware: GPU numbers on 1x NVIDIA H100 80GB HBM3, CUDA 12.4. CPU baselines on 2x Xeon Platinum 8481C (104 cores /
208 threads), measured with `nice -n 10` and **32 threads** while the machine was shared with other jobs (1-minute
load average 31–42, recorded per row in the CSV). All measured 2026-12-06.

### Speed

GPU: `results/orb_bitcore.csv`. CPU: `results/orb_baselines.csv` (BF latency = median single-frame call at 32
threads over 200 frames; BoW latency = median of the whole single-frame pipeline on **1 thread**, Python overhead
included; HNSW = batch, 32 threads).

| seq | map desc | GPU latency (mean / median) ms | GPU batch ms/frame | GPU comparisons/s | CPU BF latency ms | CPU BF batch ms/frame | FAISS flat ms/frame | BoW latency ms (1 thr) | HNSW ef=16 ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 2,798,418 | 1.59 / 1.53 | 1.28 | 4.4e12 | 56.8 | 56.9 | 412 | 1.28 | 2.2 |
| 02 | 6,983,834 | 2.68 / 2.64 | 2.37 | 5.9e12 | 140.2 | 137.5 | 1817 | 1.58 | 3.6 |
| 05 | 2,199,998 | 1.42 / 1.37 | 1.11 | 4.0e12 | 44.3 | 43.6 | 320 | 1.26 | 2.1 |
| 06 | 799,249 | 0.98 / 0.88 | 0.67 | 2.4e12 | 18.1 | 16.1 | 83 | 1.17 | 1.2 |

* GPU vs CPU exact brute force: 18–52x on single-frame latency (mean GPU latency vs median CPU latency), 24–58x in
  batch mode.
* Exactness: on all four sequences, the GPU top-2 distances equal the CPU brute force for all 12.5 M query
  descriptors (`exact = 1` in `results/orb_bitcore.csv`); indices differ only at equal-distance ties.
* BoW is in a different cost class in batch mode (0.12–0.15 ms/frame); most of its ~1.2 ms single-frame latency is
  Python/numpy overhead (the C++ tree transform is about 1 ms on one thread).
* Index build at 32 threads: BoW map database 0.1–1.0 s; BF lane-transpose < 0.1 s; HNSW 2–40 s; IVF train + add
  19–26 s. GPU map prep (sort + pack + upload) has no index to build.

### Place-recognition quality (τ = 4 m; `results/orb_baselines.csv`, full sweep there)

| seq | method | R@1 | P100 | AP | R@1 10 m | P100 10 m | desc recall | ms/frame (batch) |
|---|---|---|---|---|---|---|---|---|
| 00 | BoW (DBoW2 + ORBvoc) | 0.946 | 0.695 | 0.936 | 0.887 | 0.763 | – | 0.15 |
| 00 | exact BF, d50 | 0.960 | 0.851 | 0.959 | 0.945 | 0.853 | 1 | 56.9 |
| 00 | exact BF, d50 + ratio 0.8 | 0.959 | 0.885 | 0.957 | 0.941 | 0.844 | 1 | 56.9 |
| 00 | HNSW ef = 16 / 64 / 256 | 0.959 / 0.960 / 0.960 | 0.850 / 0.850 / 0.853 | 0.957–0.959 | 0.943–0.947 | 0.85 | 0.814 / 0.958 / 0.995 | 2.2 / 7.1 / 25.2 |
| 00 | IVF nprobe = 1 / 16 / 64 | 0.960 / 0.960 / 0.962 | 0.834 / 0.857 / 0.851 | 0.959–0.960 | 0.944–0.945 | 0.84–0.85 | 0.317 / 0.858 / 0.975 | 3.1 / 7.6 / 16.3 |
| 02 | BoW | 0.805 | 0.659 | 0.800 | 0.763 | 0.689 | – | 0.14 |
| 02 | exact BF, d50 | 0.805 | 0.418 | 0.792 | 0.796 | 0.754 | 1 | 137.5 |
| 02 | exact BF, d50 + ratio 0.8 | 0.801 | 0.456 | 0.790 | 0.793 | 0.752 | 1 | 137.5 |
| 02 | HNSW ef = 16 / 64 / 256 | 0.805 | 0.470 / 0.439 / 0.404 | 0.792–0.794 | 0.796–0.799 | 0.75–0.77 | 0.768 / 0.939 / 0.991 | 3.6 / 10.7 / 36.8 |
| 02 | IVF nprobe = 1 / 16 / 64 | 0.801 / 0.805 / 0.805 | 0.606 / 0.453 / 0.425 | 0.792–0.796 | 0.796 | 0.75–0.77 | 0.304 / 0.860 / 0.977 | 3.7 / 13.2 / 39.4 |
| 05 | BoW | 0.908 | 0.740 | 0.900 | 0.748 | 0.655 | – | 0.12 |
| 05 | exact BF, d50 | 0.938 | 0.844 | 0.936 | 0.821 | 0.703 | 1 | 43.6 |
| 05 | exact BF, d50 + ratio 0.8 | 0.929 | 0.809 | 0.927 | 0.878 | 0.703 | 1 | 43.6 |
| 05 | HNSW ef = 16 / 64 / 256 | 0.933 / 0.936 / 0.936 | 0.837 / 0.841 / 0.844 | 0.932–0.934 | 0.81–0.83 | 0.70–0.71 | 0.834 / 0.966 / 0.996 | 2.1 / 6.8 / 25.6 |
| 05 | IVF nprobe = 1 / 16 / 64 | 0.929 / 0.933 / 0.938 | 0.692 / 0.835 / 0.844 | 0.927–0.937 | 0.84–0.87 | 0.70–0.71 | 0.316 / 0.858 / 0.975 | 3.4 / 6.9 / 13.7 |
| 06 | BoW | 0.952 | 0.784 | 0.947 | 0.996 | 0.934 | – | 0.12 |
| 06 | exact BF, d50 | 0.974 | 0.929 | 0.973 | 1.000 | 0.996 | 1 | 16.1 |
| 06 | exact BF, d50 + ratio 0.8 | 0.967 | 0.918 | 0.966 | 1.000 | 0.993 | 1 | 16.0 |
| 06 | HNSW ef = 16 / 64 / 256 | 0.974 | 0.918 / 0.929 / 0.929 | 0.973 | 1.000 | 0.99–1.0 | 0.887 / 0.981 / 0.999 | 1.2 / 4.3 / 15.5 |
| 06 | IVF nprobe = 1 / 16 / 64 | 0.978 / 0.974 / 0.974 | 0.903 / 0.929 / 0.929 | 0.973–0.977 | 1.000 | 0.99–1.0 | 0.344 / 0.858 / 0.974 | 3.1 / 6.0 / 9.7 |

FAISS `IndexBinaryFlat` gives the same quality as the exact BF rows (same matches).

GPU matcher quality (d50 voting), computed with `eval_gpu.py` from `orb_reloc`'s per-frame output (these per-frame
files are not included in `results/`): R@1 / P100 / AP at 4 m = 00: 0.957 / 0.850 / 0.956; 02: 0.805 / 0.415 / 0.792;
05: 0.933 / 0.844 / 0.932; 06: 0.974 / 0.929 / 0.973. These differ from the CPU exact BF rows by ≤ 0.003 because
the two implementations break equal-distance ties differently.

### Radius-limited top-k (negative result; `results/orb_bitcore_radius.csv` vs `results/orb_bitcore.csv`)

Idea: matching only cares about neighbours with distance ≤ 50, so start the top-k bound at 50 instead of first
scanning a few small rounds to obtain a bound. On a random synthetic map (600 k descriptors) it was 2.7x faster
(2.7 → 1.0 ms/frame in the original measurement, not stored in `results/`; re-running the quick-run data above with
`radius=1` gives 0.99 → 0.45 ms latency and 0.655 → 0.282 ms/frame batch, real output on 2026-12-06). On KITTI it is
about **2x slower**:

| seq | latency mean ms: default → radius | batch ms/frame: default → radius |
|---|---|---|
| 00 | 1.59 → 3.17 | 1.28 → 2.75 |
| 02 | 2.68 → 5.79 | 2.37 → 5.38 |
| 05 | 1.42 → 2.72 | 1.11 → 2.30 |
| 06 | 0.98 → 0.76 | 0.67 → 0.73 |

Real scenes have repeated texture: many query descriptors have more than a thousand neighbours within radius 50,
the 1024-entry candidate buffer overflows and the whole batch falls back to the ordinary top-k (with 64 frames per
batch, all 49 batches of a run fell back). The ordinary top-k bound tightens to the true second-nearest
distance during the scan and keeps far fewer candidates. The variant is therefore off by default (`radius=1` turns
it on).

## Conclusion / limitations

* **Partly holds.** The GPU result is identical to the CPU exact brute force (distances on all 12.5 M query
  descriptors) and 18–52x faster per frame, at a latency (1.0–2.7 ms/frame) comparable to single-frame BoW.
* **Exactness itself adds no quality here.** CPU binary HNSW at efSearch = 16 (32 threads, 1.2–3.6 ms/frame,
  descriptor recall 77–89%, i.e. ~80%) gives almost the same R@1 / P100 / AP as exact matching; even IVF at
  nprobe = 1 (32% descriptor recall) is within about 1 point of exact R@1. Consecutive map frames hold
  near-duplicate descriptors, so wrong descriptor matches still vote for a nearby frame. The quality gain over BoW
  comes from matching descriptors directly, not from exactness. Against ANN, the engine only offers no index build
  and somewhat lower latency. Exact matches might matter where the matches themselves are used (2D–3D
  correspondences for PnP), which this protocol does not test.
* **vs. bag-of-words:** higher recall at 100% precision on 3 of 4 sequences (0.850 vs 0.695 on 00, 0.844 vs 0.740 on
  05, 0.929 vs 0.784 on 06, i.e. 10–15 points), **lower on 02** (0.415 vs 0.659). R@1 is only 0–3 points better.
* **No geometric verification on either side** and no temporal consistency check. A real SLAM loop-closure stage
  verifies geometrically; the comparison should be repeated with it before drawing conclusions for SLAM.
* Sequence 02 has a ceiling: 48 of 287 positives revisit the place in the opposite direction (heading > 90 deg), so
  no appearance-only method can exceed R@1 = 0.833; all methods land at about 0.80.
* `d1 ≤ 50` is loose for OpenCV ORB: about 85% of query descriptors pass and negative queries still collect around 7
  votes. A tighter threshold or the ratio test moves P100 by a few points in either direction.
* The **radius-limited top-k** was 2.7x faster on synthetic data and 2x slower on real data (above); synthetic
  tuning must be re-checked on real data.
* Deployment: a robot does not carry an H100, so this is only a server-side use case.
* ORB is plain OpenCV ORB (2000 features, `image_0`); ORB-SLAM's grid/octree keypoint distribution is not used.
* CPU timings were taken on a shared machine (load average 31–42) at 32 of 208 threads.
* KITTI is CC BY-NC-SA 3.0 (non-commercial); derived descriptor files fall under the same terms. The ORBvoc
  vocabulary (ORB-SLAM2, GPLv3) is used only as a baseline input and is not included in this repository.
