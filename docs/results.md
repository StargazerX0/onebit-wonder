# Measured results

This page collects the measured numbers of the project as reference tables, grouped by topic. Every table names the raw
file in [`../results/`](../results/) that it comes from and the command that produces it. Estimates and published
third-party numbers are kept apart in [section 6](#6-estimates-and-published-third-party-numbers). Things that were tried
and did not work are in [`negative_results.md`](negative_results.md); the engine design is described in
[`engine.md`](engine.md), the API in [`api.md`](api.md), the application survey and ranking in
[`applications.md`](applications.md), and related work in [`prior_work.md`](prior_work.md).

All measurements were taken on 2026-12-06 on the machine described below.

A small number of figures were recorded during development but their raw output is not in `results/`. They are marked
**(no raw file)** wherever they appear.

## Hardware and software

| | |
|---|---|
| GPU | 8 x NVIDIA H100 80GB HBM3 (SM 9.0a, 132 SMs). Single-GPU numbers use one GPU; multi-GPU numbers state the GPU count |
| Driver / CUDA | 550.90.07 / CUDA 12.4.131 (nvcc `-arch=sm_90a`) |
| CPU | 2 x Intel Xeon Platinum 8481C @ 2.70 GHz (Sapphire Rapids, 104 cores / 208 threads, AVX-512 VPOPCNTDQ; AMX not exposed by the 5.10 kernel), 1.8 TB RAM |
| OS / compiler | Debian, Linux 5.10; gcc 10.2.1 |
| HBM read bandwidth (measured) | 3011.6 GB/s (`bench/membw.cu`, simple sum kernel) |
| CPU memory read bandwidth (measured) | 395.4 GB/s with 104 threads (`bench/membw_cpu.cpp`, STREAM-style read-only sum) |

Raw files: [`../results/hardware.txt`](../results/hardware.txt), [`../results/hbm_bandwidth.txt`](../results/hbm_bandwidth.txt),
[`../results/baseline_cpu.md`](../results/baseline_cpu.md) (CPU details and full STREAM table).

```bash
$BUILD/membw                                                    # -> results/hbm_bandwidth.txt
OMP_NUM_THREADS=104 OMP_PROC_BIND=spread OMP_PLACES=cores $BUILD/membw_cpu
```

**Not measured:** A100, Blackwell, GH200, other driver or CUDA versions.

## Units and conventions

- **bit-MAC**: one AND of two bits plus one accumulation into the popcount; a 1-bit GEMM of size M x N x K performs
  M·N·K bit-MACs.
- **TOPs/s** = 2 x bit-MAC/s / 10^12 (one multiply-accumulate counted as two operations). This is the convention that
  reproduces the published numbers we compare against (see [section 1](#1-peak-1-bit-throughput)).
- **pairs/s**: vector pairs compared per second, M·N / time. At K bits, pairs/s x K = bit-MAC/s.
- **Peak share** of an engine run = its bit-MAC/s divided by the measured register-level peak of 7.69e15 bit-MAC/s.
- **Exact** means: every pair is actually computed (no index, no pruning of the comparison, no approximation), and the
  output (index and distance, or the full hit list) is identical element by element to a CPU reference on the same
  bit vectors. Where data is binarized first (embeddings, MinHash), "exact" refers to the binary representation, not
  to the original float or set similarity.
- Hamming distance is derived from AND+popcount as |a| + |b| - 2·popcount(a AND b), using precomputed popcounts
  (XOR is not available in the Hopper 1-bit tensor core path).
- Unless stated otherwise: K = 1024 bits, random codes, library sorted by popcount.

---

## 1. Peak 1-bit throughput

Register and shared-memory loops only (no global memory traffic); best of 3 runs per configuration.

| Benchmark | Best configuration | bit-MAC/s | TOPs/s |
|---|---|---|---|
| B: `wgmma m64n256k256 b1.and.popc` (SASS `BGMMA`) | 1 warpgroup per block, 2 blocks/SM, 4 instructions per commit group | **7.69e15** | 15,373 |
| B: `wgmma m64n128k256` | 4 warpgroups per block, 2 blocks/SM | 7.47e15 | 14,947 |
| B: `wgmma m64n64k256` | 1 warpgroup per block, 4 blocks/SM | 6.94e15 | 13,881 |
| A: `mma.sync m16n8k256 b1.and.popc` (SASS `BMMA`) | >= 4 independent accumulator sets per warp, >= 8 warps/SM | **5.34e15** | 10,685 |
| C: CUDA-core `popc(a & b)`, 64-bit words | 1024 threads per block, 2 blocks/SM | **1.345e14** | 269 |
| C: CUDA-core `popc(a & b)`, 32-bit words | same | 1.344e14 | 269 |
| D: INT8 `wgmma m64nNk32 s8` (SASS `IGMMA`) | N=128, 8 instructions per group, 4 warpgroups/block, 1 block/SM (N=64 and N=128 were swept) | 9.71e14 int8 MAC/s | - |

Ratios: B/A = 1.44, B/C = 57, A/C = 40. Per multiply-accumulate, the 1-bit path is 7.9x the INT8 tensor-core path
(7.69e15 / 9.71e14), and its operands take 1/8 of the memory.

Observations:
- With N=256 each thread holds 128 accumulators; using >= 2 warpgroups per block then drops throughput to 6.1e15.
  N=128 is insensitive to the number of warpgroups per block.
- The `mma.sync` result (10,685 TOPs/s) agrees with the published GH200 number for the same 16x8x256 AND instruction
  (10,276 TOPs/s, arXiv 2505.03269, Table I). That paper does not define TOPs; we assume 1 bit-MAC = 2 ops, which is
  consistent with its A100 figure of 4992 matching the NVIDIA data-sheet binary peak. We found no published `wgmma`
  1-bit throughput number to compare the BGMMA result with.

**SASS evidence.** Disassembly of the microbenchmark binary contains `BGMMA.64x{8,16,32,64,128,256}x256.AND.POPC`
(31 instances each) and `BMMA.168256.AND.POPC` (243 instances), i.e. the PTX really lowers to the 1-bit tensor-core
instructions. The operand layout (core matrix = 8 vectors x 16 bytes, LSB first within a byte, two core matrices per
k256 instruction; accumulator register mapping) was probed on the hardware and is documented in [`engine.md`](engine.md).

Raw files: [`../results/microbench.csv`](../results/microbench.csv) and [`../results/microbench.txt`](../results/microbench.txt)
(all A/B/C configurations), [`../results/microbench_int8.csv`](../results/microbench_int8.csv) (D),
[`../results/sass_evidence.txt`](../results/sass_evidence.txt) (instruction counts from `cuobjdump -sass`).

```bash
$BUILD/microbench          # A/B/C -> results/microbench.{txt,csv}
$BUILD/microbench_int8     # D     -> results/microbench_int8.csv
$BUILD/test_layout         # operand layout and results checked against the CPU
```

---

## 2. Engine throughput

The full engine (`kernels/bitcore.cuh`): library and queries stored in global memory in BGMMA core-matrix order,
global-to-shared copies by TMA bulk copy, library tile = 128 vectors, query tile = 64 vectors, `K/256` instructions of
`wgmma m64n128k256` per tile pair, and a fused epilogue in registers. W = warpgroups per CTA, LG = resident library
tiles per CTA. "none" = GEMM only, no epilogue; "top-1" = nearest neighbour by Hamming; "threshold" = the threshold-join epilogue with the predicate `10c >= 7(|q|+|l|)`, which selects no pair (random 1024-bit codes have no pair above Tanimoto 0.7 either), so it measures the epilogue fast path with zero hits.

### 2.1 Search (M = 5632 queries) and join (M = N = 1e6)

| Scenario | K | No epilogue: pairs/s (peak share) | top-1 Hamming | Threshold (zero hits) | Epilogue share of time |
|---|---|---|---|---|---|
| Search M=5632, N=1e7, W=1 LG=2 | 256 | 1.97e13 (65.5%) | 8.75e12 | 8.10e12 | 56% |
| same | 512 | 1.28e13 (85.2%) | 6.88e12 | 6.57e12 | 46% |
| same | 1024 | 7.11e12 (94.6%) | 4.98e12 | 4.92e12 | 30% |
| same | 2048 | 3.62e12 (96.5%) | 2.76e12 | 2.53e12 | 24% |
| Search M=5632, **N=1e8**, W=1 LG=2 | 1024 | 7.14e12 (95.1%) | **5.23e12 (107.7 ms per call)** | 4.94e12 | 27% |
| Join M=N=1e6, W=2 LG=6 | 256 | 1.85e13 | 5.41e12 | 7.72e12 | 58-71% |
| same | 1024 | 6.81e12 (90.7%) | 3.70e12 | 4.57e12 | 33-46% |
| same | 2048 | 3.25e12 (86.5%) | 2.15e12 | 2.23e12 | 31-34% |
| Bandwidth-limited: M=64, N=1e8 | 1024 | 1.60e12 | 1.60e12 (3.99 ms to scan 12.8 GB) | - | ~0 |

Timings at K=1024 for reference: no epilogue 7.9 ms (5632 x 1e7, = 7.3e15 bit-MAC/s, 95% of peak); top-1 11.3 ms;
top-1 at K=256 6.4 ms; top-1 at K=2048 20.4 ms.

Observations:
- **Compute-bound regime.** Without epilogue the full memory pipeline reaches 95% of the register-level peak
  (7.3e15 bit-MAC/s). With the fused top-1 or threshold epilogue, end-to-end throughput at K=1024 is 4.9-5.2e12
  pairs/s (66-70% of peak); at K=2048 it is 73%.
- **Epilogue share** grows as K shrinks: about 30% at K=1024 and about 55% at K=256, because the epilogue costs at
  least one CUDA-core operation per pair while the tensor-core work per pair is proportional to K. At short K the
  bottleneck is output processing, not the tensor core.
- **Bandwidth-limited regime.** With only 64 queries per scan, scanning the 12.8 GB library takes 3.99 ms = 3.2 TB/s,
  equal to or slightly above the HBM read bandwidth measured with the simple sum kernel (3.01 TB/s), i.e. about 100%
  of HBM bandwidth. More tensor-core throughput cannot help here; queries must be batched (thousands per scan).
- **Best CTA shape.** The best configuration is not "one large CTA per SM with many resident library tiles" but
  **1 warpgroup per CTA with only 2 resident library tiles (48 KB shared memory, 4 CTAs/SM)**. Query-tile reloads
  hit in L2; the measured TMA throughput is 2.6-3.7 TB/s.
- **No dedicated producer warp is needed.** Thread 0 issuing the TMA bulk copies is enough to reach 95% of peak;
  warp-specialized producer/consumer pipelines were not necessary.
- **Library sort order matters.** Without sorting the library by popcount, top-1 is 4.0x slower at M=5632, N=1e7, K=1024 (44.5 ms vs 11.1 ms, `results/engine_sort_effect.txt`; the per-tile bound
  becomes loose and the slow path fires often). Sorting is part of the recipe ([section 4](#4-optimization-recipe)).

Raw file: [`../results/engine.csv`](../results/engine.csv) (all modes, K, W/LG shapes, including W=2/LG=6 and W=4/LG=12
rows for the search case and W=1/LG=2 rows for the join case). Roofline figure:

![roofline](../results/roofline.png)

```bash
$BUILD/bench_engine 5632 10000000 1024 all 1 2 1 results/engine.csv   # M N K mode W LGcap sort csv
$BUILD/bench_engine 5632 100000000 1024 all 1 2 1 results/engine.csv
$BUILD/bench_engine 1000000 1000000 1024 all 2 6 1 results/engine.csv
$BUILD/bench_engine 64 100000000 1024 top1 1 2 1 results/engine.csv
python3 bench/roofline.py                                             # -> results/roofline.{png,svg}
```

---

## 3. Baselines

All at K = 1024. The engine figure used for the ratios is top-1 at 4.98-5.23e12 pairs/s (section 2).

| Baseline | Configuration | pairs/s | Engine top-1 relative to it |
|---|---|---|---|
| CPU AVX-512 VPOPCNTDQ (own code) | `kernels/cpu_baseline.cpp`, 104 threads (one per physical core), blocked, fused top-1; M=5632, N=1e7 | 7.97e10 | ~63x |
| same, thread sweep (M=5632, N=1e6) | 52 / 104 / 208 threads | 3.99e10 / 7.84e10 / 7.44e10 | |
| same, threshold (Tanimoto >= 0.7), N=1e7 | 104 threads | 7.56e10 | |
| CPU third-party: FAISS `IndexBinaryFlat` top-1 (M=5632, N=1e6) | 52 threads (best); 104 threads 1.60e9; 208 threads 1.52e8 | 1.99e9 | ~2500x (not designed for batched search; reference only) |
| GPU CUDA core, same H100 | `kernels/popc_baseline.cuh`, 64-bit `popc(a & b)`, shared-memory tiling, same fused register top-1 epilogue; M=5632, N=1e6 | 1.24e11 at N=1e6, 1.26e11 at N=1e7 (`results/popc_baseline.txt`) | N=1e6: 31x (top-1, engine 3.9e12) / 39x (threshold, engine 4.7e12); N=1e7: 41x / 40x; top-1 results identical. 39-42x in the mosaic application (section 5.1) |
| GPU INT8 tensor core (upper bound) | bits expanded to bytes on `wgmma s8`; register-level peak only, no epilogue: 9.71e14 MAC/s / 1024 | <= 9.5e11 (upper bound) | >= 5x, and the library takes 8x the memory |

Notes:
- The CUDA-core baseline reaches 1.24e11 pairs/s, which is 94% of its own register-level peak (1.345e14 bit-MAC/s /
  1024), so it is not a straw man. Its top-1 results are identical to the engine's for all 5632 queries.
- The CPU baseline reads at most what the 395 GB/s memory system allows; data is fixed-seed uniform random, best of 3
  runs after one warm-up. Full description, all rows and the STREAM table: [`../results/baseline_cpu.md`](../results/baseline_cpu.md).
- Against the all-pairs fingerprint workload (section 5.2), the same baselines give: CPU 7.6-8.0e10 pairs/s -> one GPU is
  ~50-56x, 8 GPUs ~400x; CUDA core 1.24e11 -> ~32-36x per GPU; INT8 upper bound -> 1-bit at least 4-5x.

Raw files: [`../results/baseline_cpu.csv`](../results/baseline_cpu.csv), [`../results/baseline_cpu.md`](../results/baseline_cpu.md),
[`../results/microbench_int8.csv`](../results/microbench_int8.csv).

```bash
OMP_PROC_BIND=close OMP_PLACES=cores CPUB_CSV=results/baseline_cpu.csv $BUILD/cpu_baseline 5632 10000000 1024 104
$BUILD/bench_popc 5632 1000000 1024        # CUDA-core baseline (M N K [LT] [csv])
$BUILD/microbench_int8                      # INT8 tensor-core peak
```

---

## 4. Optimization recipe

Gain of each step, measured on one H100 at K=1024, M=5632 queries, library sorted by popcount, unless noted. These are
development measurements taken as the kernel evolved; the intermediate kernels are not kept, so apart from the final
values (which appear in `results/engine.csv` and the application results) these figures have **no raw file**.

| # | Change | Before | After | Note |
|---|---|---|---|---|
| 0 | Baseline: CUDA-core 64-bit popc, register top-1 | - | 1.24e11 pairs/s | `kernels/popc_baseline.cuh` |
| 1 | Switch to BGMMA (`wgmma m64n128k256 b1`), library/queries pre-arranged in core-matrix order + TMA bulk copy, 4 warpgroups/CTA, 12 resident tiles; epilogue slow path indexes the accumulators dynamically (`d[i]`) | 1.24e11 | 4.8e11 (top-1, N=1e7) | The dynamic index pushes all 64 accumulators into local memory |
| 2 | Fully unroll the slow path; accumulators only accessed with constant indices | 4.8e11 | 4.25e12 | **8.8x**; accumulators stay in registers |
| 3 | CTA shape W=4, LG=12 -> W=2, LG=6 (2 CTAs/SM) | 3.87e12 (N=4e6) | 4.50e12 | +16% |
| 4 | CTA shape -> W=1, LG=2 (4 CTAs/SM, 48 KB shared memory) | 4.50e12 | 4.76e12 (N=4e6); 4.98e12 (N=1e7); 5.23e12 (N=1e8) | Query tiles hit in L2; 95% of peak without epilogue. The N=1e7 and N=1e8 values are in `results/engine.csv` |
| 5 | Sort the library by popcount (\|l\| nearly constant within a tile, tighter bound) | 1.10e12 (unsorted, W=4) | 3.87e12 | 3.5x |
| 6 | First `wgmma` of each tile uses scale-d = 0 | - | - | Saves 64 zeroing instructions per tile; not timed separately |
| 7 | CTA -> library group mapping through a multiplicative permutation (library still stored sorted by popcount) | 22.2 ms/frame (real 1e7 gallery, 5600 tiles) | 11.3 ms/frame | 2x; random data unaffected |
| 8 | Top-k small rounds: split CTAs over query tiles too (`qSplit`, keep about 1000 CTAs) | 22.3 ms (10k queries x 1e6 library, k=10, top-k part) | 6.2 ms | 3.6x; end-to-end retrieval QPS 389k -> 1.05M (the 1.05M value is in `results/retrieval_bitcore.csv`) |
| 9 | Retrieval: pinned host memory for queries and results | 28.8 ms/batch (k'=10) | 25.7 ms/batch | -3.1 ms end to end (upload + binarization is now 1.6 ms; not timed separately before) |

---

## 5. Applications

### 5.1 Video mosaic over a 1e8-image gallery

Every video frame is cut into tiles; each tile is matched to its **exact** L1-nearest gallery image. Encoding: 8x8 RGB,
6 levels per channel (0..5) -> 5-bit thermometer code -> 960 bits, zero-padded to 1024. With the thermometer code,
Hamming distance equals the L1 distance of the quantized pixels (`tests/test_thermo.cpp`: 200,000 random and extreme
inputs, all equal). Time per frame = frame upload + GPU tiling/encoding + exact top-1 search; rendering adds about
0.1 ms; video file I/O is not included.

Gallery: Megalith-10m (Flickr photos marked public domain / CC0 / US government work / no known copyright; link list
MIT; not a face dataset). 9,151,755 photos were downloadable (95.5% of 9.58M links); after deduplication (section 5.3)
**8,948,814** real photos remain. The 1e6 gallery is 1e6 distinct photos; the 1e7 gallery is 2 variants per photo
(full image + horizontal flip); the **1e8 gallery is 8.9M real photos x 12 crops/flips** (full image and 24x24 crops,
each with flip). It is not 1e8 distinct photos.

**Final (cleaned) gallery, measured while rendering the demo video:**

| Gallery | Tiles/frame | Comparisons/frame | 1-bit tensor core | CUDA core, same GPU (64-bit popc) | Speed-up |
|---|---|---|---|---|---|
| 1,000,000 | 2,040 (60x34) | 2.04e9 | 1.01 ms | - | - |
| 10,000,000 | 5,600 (100x56) | 5.6e10 | 11.1 ms (90 fps) | 439 ms | 39x (split-screen run: 11.3 ms vs 438.7 ms) |
| 100,000,000 | 5,600 | 5.6e11 | 105.2 ms (9.5 fps) | 4421 ms | 42x |
| 100,000,000, 8 x H100 | 5,600 | 5.6e11 | 14.3 ms (69.8 fps) | - | library split over 8 GPUs, top-1 merged on the host |
| 100,000,000, 8 x H100, optional neighbour-dedup | 5,600 | 5.6e11 | 23.3 ms | - | not exact top-1 when enabled (marked in the video) |

Raw file: [`../results/mosaic_demo_stats.json`](../results/mosaic_demo_stats.json) (fields: gallery size, tiles,
tensor-core ms, GPU count or CUDA-core ms).

**Earlier gallery version** (951,265 real photos x 106 crop/flip/brightness variants), segment means from [`../results/mosaic_render_run1.log`](../results/mosaic_render_run1.log) (the 8-GPU mean is from the second render log, `mosaic_render_run2.log`):
1e6: 0.90 ms (1106 fps); 1e7: 11.3 ms (88 fps) vs CUDA core 438 ms (2.28 fps), 38x; 1e8: 108.6 ms (9.2 fps,
5.2e12 pairs/s) vs 4430 ms (0.23 fps), 41x; 1e8 on 8 GPUs: 14.7 ms (68 fps).

Notes:
- GPU memory at 1e8: codes 12.8 GB + popcounts/metadata 0.6 GB + 32x32 base images 2.9 GB. The bottleneck is the search
  itself (tensor core about 70%, epilogue about 30%); upload, encoding and rendering together take < 1 ms.
- **Real galleries need the scattered scan order.** The first run on a real gallery reached only 45 fps (random codes:
  88 fps). The library is sorted by popcount (= brightness); scanning it in storage order means the best match of each
  tile keeps improving monotonically, so the slow path fires all the time. Mapping CTAs to library groups through a
  multiplicative permutation restores 88 fps (recipe step 7; [`negative_results.md`](negative_results.md) item 4).
- Large uniform areas (sky) pick the same image repeatedly. This is the correct exact top-1 result; no repetition
  penalty is applied unless the optional `dedup=` option is used.
- Demo video: [`../assets/mosaic_demo.mp4`](../assets/mosaic_demo.mp4) (1600x896, 24 fps, 62 s): 1e6 -> 1e7 -> 1e8 (one
  GPU) -> 1e8 (8 GPUs), tensor core vs CUDA core split screen for 1e7 and 1e8 (real-time simulation: a frame is shown only
  after its measured GPU time has elapsed), zoom-ins showing that every tile is a real photo, the optional neighbour
  dedup, and a summary card. All on-screen numbers were measured during rendering.

Correctness: [`../results/mosaic_check.txt`](../results/mosaic_check.txt) (earlier gallery) and
[`../results/mosaic_check_clean_1e7.txt`](../results/mosaic_check_clean_1e7.txt) (cleaned gallery); see section 7.

```bash
$BUILD/build_gallery $DATA/base32.npy 10000000 $DATA/gallery_10000000       # see apps/mosaic/DATA.md
$BUILD/mosaic gallery=$DATA/gallery_10000000 base=$DATA/base32.npy input=$DATA/input_clip_1280x720.rgb w=1280 h=720 frames=0:100 grid=100x56 mode=tensor stats=/dev/stdout
$BUILD/mosaic ... mode=popc        # CUDA-core comparison
$BUILD/mosaic ... mode=check       # correctness check
$BUILD/mosaic gallery=$DATA/gallery_100000000 ... gpus=0,1,2,3,4,5,6,7
python3 apps/mosaic/make_demo.py   # renders the demo video and writes the stats JSON
```

### 5.2 All-pairs similarity of 1e8 molecular fingerprints

Full self-join of the first 1e8 parseable PubChem molecules, 1024-bit ECFP4 fingerprints (RDKit Morgan radius 2), with
a Tanimoto threshold: no index, no approximation, no pruning (every pair's intersection is computed). Triangular scan
q < l, W=1 LG=2 unless noted, fused threshold epilogue; time includes copying hits back to the host but not reading the
file and sorting/packing (14.3 s for 1e8).

| Data | N | Pairs | Threshold | GPUs | Time | pairs/s | Hits | Check |
|---|---|---|---|---|---|---|---|---|
| PubChem ECFP4-1024 | 1e6 | 5.0e11 | Tanimoto >= 0.8 | 1 | 0.155 s | 3.22e12 | 965,462 | **identical** to the full CPU result (83.0 s, 208 threads) |
| same | 1e7 | 5.0e13 | >= 0.9 | 1 | 12.55 s (W=2 LG=6) | 3.98e12 | 9,315,878 | 1e6 random pairs + 1e6 stored hits recomputed, 0 differences |
| same | 1e7 | 5.0e13 | >= 0.9 | 8 | 2.17 s (W=2 LG=6) | 2.31e13 | 9,315,878 | same |
| same | 1e8 | 5.0e15 | >= 0.9 | 8 | **159.4 s** | **3.14e13** (3.92e12 per GPU) | 1,951,224,901 | 1e6 random pairs: 0 differences; 1e6 stored hits recomputed: 0 wrong |
| same | 1e8 | 5.0e15 | >= 0.9 | 1 | 1166.5 s (19.4 min) | 4.29e12 | 1,951,224,901 | same, 0 differences |

Raw files: [`../results/allpairs.csv`](../results/allpairs.csv), [`../results/allpairs_verify_1M.txt`](../results/allpairs_verify_1M.txt),
[`../results/allpairs_10M_t090.txt`](../results/allpairs_10M_t090.txt), [`../results/allpairs_100M_8gpu.txt`](../results/allpairs_100M_8gpu.txt),
[`../results/allpairs_100M_1gpu.txt`](../results/allpairs_100M_1gpu.txt), [`../results/allpairs_100M_8gpu_run1_overflow.txt`](../results/allpairs_100M_8gpu_run1_overflow.txt).

Notes:
- Hit distribution at 1e8: [0.90, 0.95): 952,049,826; [0.95, 1.0): 400,763,384; = 1.0 (identical fingerprints):
  598,411,691. Many stereoisomers, isotopologues and salts in PubChem have identical ECFP4 fingerprints.
- Data: PubChem CID-SMILES (2026-12-05 release); of 100,013,788 rows, 13,788 failed to parse or timed out and were
  skipped (see [`../apps/allpairs/DATA.md`](../apps/allpairs/DATA.md)). Mean popcount 44.9 bits set (min 1, max 339).
- The epilogue does not cost a factor of 2-3: one GPU does the full 1e8 join in 19.4 min at 4.29e12 pairs/s, close to
  the engine's top-1/threshold throughput on random data.
- **Multi-GPU scaling is not linear**: at 1e7, 8 GPUs give 5.8x (12.55 s -> 2.17 s) because each GPU loads its own copy
  and the triangular blocks are uneven; at 1e8, 8 GPUs give 7.3x (1166.5 s -> 159.4 s). Every GPU holds a full copy of
  the library.
- **Hit-buffer overflow on the first 1e8 run.** The first 8-GPU run (154.8 s) had one chunk with more hits than the
  2.68e8-entry hit buffer (a cluster of identical fingerprints, > 2.7e8 pairs in a single chunk). The hit **count** was
  correct (1,951,224,901) but 63.4M hits were not stored (1,887,789,506 stored). Re-running with a 2^30-entry buffer
  (159.4 s) had no overflow. The raw output of the overflowed run is kept in `allpairs_100M_8gpu_run1_overflow.txt`;
  see [`negative_results.md`](negative_results.md) item 5.
- **Sparse fingerprints give no speed-up.** With on average 45 of 1024 bits set, the engine is exactly as fast as on
  dense data: the tensor core does dense work. CPU tools in the chemfp family can prune with popcount bounds; this
  engine uses the bounds only to skip the epilogue slow path. Indexed or pruned CPU methods may do less work at high
  thresholds.

```bash
python3 apps/allpairs/make_fingerprints.py ...     # see apps/allpairs/DATA.md
$BUILD/allpairs $DATA/fp/pubchem_ecfp4_1024_10M.bin 1000000 num=8 den=10 verify=1
$BUILD/allpairs $DATA/fp/pubchem_ecfp4_1024_10M.bin 10000000 num=9 den=10 gpus=0 sample=1000000 csv=results/allpairs.csv
$BUILD/allpairs $DATA/fp/pubchem_ecfp4_1024_100M.bin 100000000 num=9 den=10 gpus=0,1,2,3,4,5,6,7 chunk=2048 cap=1073741824 sample=1000000 csv=results/allpairs.csv
```

### 5.3 Image near-duplicate detection (9.15M photos)

All 9,151,755 downloaded Megalith-10m photos are hashed with a 256-bit pHash and all 4.19e13 pairs are compared exactly
by Hamming distance on one H100.

| Step | Result |
|---|---|
| Hash | pHash-256: 32x32 grayscale -> DCT -> 16x16 low-frequency block; bit = coefficient > median of the 255 AC coefficients. Why: 64-bit hashes collide too often at 1e7 scale; 256 bits are exactly one `wgmma` (no padding of K); the median threshold makes every hash have popcount ~127 (measured: 125-127), so tile bounds are naturally tight. CPU, 208 threads: 2.3 s **(no raw file)** |
| All pairs (1 x H100) | N=9,151,755, 4.19e13 pairs: **6.07 s** at Hamming <= 64 (6.90e12 pairs/s, 736,437 pairs); 6.10 s at Hamming <= 40 (6.86e12 pairs/s, 311,549 pairs). The time does not depend on the threshold. 1e6 random pairs + all stored hits recomputed on the CPU: 0 differences. On a 2M-image snapshot the GPU pair list equals a CPU brute force (64 threads, 52 s; 35,159 pairs) **(no raw file)** |
| Threshold | T = 40. Distance histogram: d = 0-4 is a spike (identical images / re-uploads, 55k pairs); 6-10 is a valley (~9.5k pairs per distance); 12-40 rises slowly (10.6k -> 18.8k); after 44 the rise accelerates (46: 21.5k, 52: 28k, 58: 42k, 64: 71k), which is the tail of unrelated images that happen to be close. Contact sheets per distance band (24 random pairs each, `apps/dedup/samples/bands_full/`): up to 44 almost all are true duplicates; from 46-52 low-texture false matches appear (a small object in the sky, night scenes); at 54-64 about 1 in 4 is a false match. Hence T = 40, before the knee |
| Duplicate groups (connected components) | 311,549 pairs -> **153,542 groups** covering 356,483 images (3.9%); keeping one per group removes 202,941 images (2.22%). Group sizes: 2: 128,962; 3: 15,299; 4: 4,054; 5: 2,311; 6-10: 2,579; 11-50: 323; > 50: 14 (largest 668, 299, 169: bursts / photo series chained by single linkage) |
| Manual check | contact sheets `groups_T40_sheet1..5.png` (not distributed, regenerate with `apps/dedup/run_dedup.sh`) + `apps/dedup/samples/groups_T40_index.md`: 50 groups drawn uniformly at random over all groups (fixed seed 5), inspected one by one. **50/50 are true near-duplicates**: about half are re-uploads / recolourings / black-and-white conversions / crops of the same photo, the rest are adjacent frames of a burst from the same viewpoint. No "different scene" false match was found. 50/50 gives a 95% lower confidence bound on precision of about 94%. Caveat: sampling is uniform over groups, so most sampled groups have 2-3 images; the largest groups are chain merges and their two most distant members may no longer look alike (the index lists the maximum in-group distance) |
| Cleaned gallery | 9,151,755 -> **8,948,814** images; the final mosaic gallery is built from the cleaned set |

Raw files: [`../results/dedup_allpairs.csv`](../results/dedup_allpairs.csv), [`../results/dedup_allpairs_full_ham64.txt`](../results/dedup_allpairs_full_ham64.txt),
[`../results/dedup_allpairs_full_ham40.txt`](../results/dedup_allpairs_full_ham40.txt), [`../results/dedup_hist_full.txt`](../results/dedup_hist_full.txt),
[`../results/dedup_groups_full_T40.txt`](../results/dedup_groups_full_T40.txt), [`../results/dedup_groups_full_T40.json`](../results/dedup_groups_full_T40.json).

**Recall against LSH.** Ground truth = the engine's exact pair list (Hamming <= 40, 311,549 pairs). Baseline: our own
bit-sampling multi-table LSH (`apps/dedup/lsh_baseline.cpp`, OpenMP 64 threads, parallel radix-sort bucketing + AVX-512
popcount exact verification of candidates). L = number of tables, b = bits sampled per table.

| Method | Configuration | Recall | Time | Candidate pairs verified |
|---|---|---|---|---|
| **Engine (1 x H100, exact)** | all 4.19e13 pairs | **1.0000** | **6.07-6.10 s** | - |
| LSH (64 threads) | L=1, b=20 | 0.296 | 0.27 s | 4.1e7 |
| LSH | L=8, b=20 | 0.681 | 0.71 s | 3.4e8 |
| LSH | L=16, b=20 | 0.817 | 1.30 s | 6.7e8 |
| LSH | L=32, b=20 | 0.924 | 2.40 s | 1.3e9 |
| LSH | L=64, b=20 | 0.978 | 4.08 s | 2.7e9 |
| LSH | L=128, b=20 | 0.9977 | 8.68 s | 5.4e9 |
| LSH | L=128, b=32 | 0.845 | 6.11 s | 9.5e6 |

Raw files: [`../results/dedup_lsh.csv`](../results/dedup_lsh.csv) (all 32 configurations on the full set, plus sweeps at
T=16 and T=32 on a 2M-image development snapshot), [`../results/dedup_lsh_faiss.csv`](../results/dedup_lsh_faiss.csv).

- LSH timings were taken while the machine had other load (load average about 140-170 on 208 threads), so they are
  somewhat pessimistic; the order of magnitude is reliable.
- Third-party reference: FAISS `IndexBinaryMultiHash` was run only on the 2M-image development snapshot
  (`dedup_lsh_faiss.csv`): the same recall takes 1.5-17 s there, mostly spent in single-threaded `add`.
- **LSH is not slow.** On high-threshold near-duplicate detection, which is exactly what LSH is best at, 64-thread CPU
  LSH reaches 92% recall in 2.4 s; it needs 128 tables and 8.7 s to reach 99.8%, which is where it ties with the
  engine's 6.1 s at 100%. The engine's advantage is that it is exact, has no parameters, and its time does not depend
  on the threshold (T=64 and T=40 both take 6.1 s); it is not faster at every recall point. The looser the threshold,
  the more tables LSH needs (exponential growth); the engine's time does not change.
- The duplicate rate is only 2.2%: Megalith-10m is fairly clean. On the 2M development snapshot, 76-98% of the
  duplicate pairs in each distance band come from the same Flickr user (bursts and repeated uploads) **(no raw file)**.
- A pitfall during development: the downloader's snapshots were not append-only (blocks finished out of order and were
  inserted in the middle), so hashes and images were briefly misaligned and contact sheets showed "d = 0 but
  completely different" false duplicates. The sheet tools now recompute and check the hash before display, and the
  final run uses the frozen, completed download.

```bash
apps/dedup/run_dedup.sh $DATA/base32_full.npy 9151755 40 0 full     # pHash -> all pairs -> histogram -> sheets -> groups -> sampled sheets
LS="1 2 4 8 16 32 64 128" BS="20 24 28 32" apps/dedup/run_lsh_sweep.sh $DATA/dedup/phash_full.bin 9151755 40 $DATA/dedup/pairs_full.bin 64 results/dedup_lsh.csv
FAISS=1 apps/dedup/run_lsh_sweep.sh $DATA/dedup/phash_test.bin 2018632 16 $DATA/dedup/pairs_test.bin 64    # FAISS reference, 2M snapshot
```

### 5.4 Binary vector retrieval vs HNSW

Pipeline: sign-binarize each embedding dimension -> exact Hamming top-k' over the whole library on the engine (no
index) -> re-rank the k' candidates with the original float vectors on the GPU -> top-10.

Data: Cohere embed-english-v3 passage embeddings of MS MARCO v2.1 (`CohereLabs/msmarco-v2.1-embed-english-v3`,
Apache 2.0), 1024 dimensions, L2-normalized. Library = first 1e6 / 1e7 vectors; queries = 10,000 further passage
vectors drawn outside the library (fixed seed; these are passage-to-passage queries, not real user queries); ground
truth = exact float32 inner-product top-10 (FAISS `IndexFlatIP`). Binarization: sign of each dimension -> 1024 bits.

| N | Method | Parameters | recall@10 | QPS (end to end) |
|---|---|---|---|---|
| 1e6 | engine + rerank | k'=50 | 0.880 | 691,449 |
| 1e6 | engine + rerank | k'=100 | 0.939 | 522,095 |
| 1e6 | engine + rerank | k'=200 | 0.971 | 391,611 |
| 1e6 | engine + rerank | k'=500 | 0.991 | 261,662 |
| 1e6 | engine + rerank | k'=1000 | 0.9966 | 167,239 |
| 1e6 | engine, no rerank | k'=10 | 0.557 | 1,337,179 |
| 1e6 | FAISS HNSW | efSearch = 32 / 64 / 128 / 256 / 512 | 0.934 / 0.968 / 0.987 / 0.994 / 0.998 | 76,615 / 44,140 / 25,382 / 12,575 / 6,902 |
| 1e6 | hnswlib | efSearch = 64 / 256 | 0.953 / 0.990 | 35,638 / 11,058 |
| 1e6 | FAISS exact brute force (float, CPU, 104 threads) | - | 1.0 | 849 |
| 1e7 | engine + rerank | k'=50 | 0.916 | 239,060 |
| 1e7 | engine + rerank | k'=100 | 0.959 | 196,920 |
| 1e7 | engine + rerank | k'=200 | 0.981 | 153,003 |
| 1e7 | engine + rerank | k'=500 | 0.993 | 98,587 |
| 1e7 | engine + rerank | k'=1000 | 0.997 | 71,512 |
| 1e7 | engine + rerank | k'=2000 | 0.9988 | 42,458 |
| 1e7 | engine, no rerank | k'=10 | 0.608 | 340,350 |
| 1e7 | FAISS HNSW | efSearch = 32 / 64 / 128 / 256 / 512 / 1024 | 0.930 / 0.963 / 0.981 / 0.990 / 0.995 / 0.998 | 43,885 / 26,078 / 15,548 / 8,370 / 4,445 / 2,516 |
| 1e7 | FAISS exact brute force (float, CPU, 104 threads) | - | 1.0 | 84 **(no raw file)** |

Summary: at 1e7 vectors, recall@10 = 0.993 at **98,587 QPS** on one H100 including the rerank, versus about 5.6-8.4k
QPS for FAISS HNSW (104 threads) at similar recall (0.990-0.995). The engine has no index (preparation = binarize +
sort + pack + upload: 0.19 s at 1e6, 11.95 s at 1e7); HNSW index build took 59 s (1e6) and 1118 s (1e7).

![QPS vs recall@10](../results/retrieval_qps_recall.png)

Raw files: [`../results/retrieval_bitcore.csv`](../results/retrieval_bitcore.csv) (all k' from 10 to 2000),
[`../results/retrieval_bitcore_1M.txt`](../results/retrieval_bitcore_1M.txt), [`../results/retrieval_bitcore_10M.txt`](../results/retrieval_bitcore_10M.txt)
(per-batch times and Hamming comparisons/s), [`../results/retrieval_hnsw.csv`](../results/retrieval_hnsw.csv) (FAISS HNSW,
hnswlib, FAISS flat; also 208-thread and single-query rows), [`../results/retrieval_hnsw_run1.csv`](../results/retrieval_hnsw_run1.csv),
[`../results/retrieval_hnsw_run2.csv`](../results/retrieval_hnsw_run2.csv), figure [`../results/retrieval_qps_recall.png`](../results/retrieval_qps_recall.png)
(also `.svg`).

**Fairness notes**
- Hardware: engine = 1 H100 (+ 1 host thread); HNSW = the CPU of the same machine, 2 x Xeon 8481C with 104 threads (one
  per physical core; 208 threads is slower), FAISS 1.16.1 `IndexHNSWFlat` M=32, efConstruction=200; hnswlib with the
  same parameters. A GPU graph index (cuVS CAGRA) was not measured; it was not attempted.
- Batch size: both sides use one batch of 10,000 queries. The engine's QPS is a throughput figure; the latency of one
  batch is 19 ms (1e6, k'=100) to 236 ms (1e7, k'=2000). **Throughput drops with small batches**: 1e6 library, 64
  queries per batch, k'=100 gives 95k QPS (0.68 ms per batch) **(no raw file)**; HNSW single-thread single-query is about
  600-6000 QPS per core (`retrieval_hnsw.csv`, batch = 1 rows). **For single-query workloads the engine has no
  advantage** (the library scan is limited by memory bandwidth).
- End-to-end QPS for the engine includes query upload (pinned memory) + GPU binarization + exact top-k' + float
  inner-product rerank + top-10 download. HNSW QPS = one `index.search` call.
- Index build: the engine has no index; preparation = binarize + sort by popcount + pack + upload: 0.19 s (1e6), 12 s
  (1e7, measured while the CPU had other work). HNSW: FAISS 59 s (1e6) / 1118 s (1e7), hnswlib 30 s (1e6), all with 208
  threads. hnswlib at 1e7 was not run.
- GPU memory: the float vectors used for the rerank are also kept on the GPU (1e7 x 1024 x 4 B = 41 GB) plus 1.28 GB of
  binary codes. At 1e8 the floats no longer fit on one GPU and the rerank would have to fetch from host memory.
- Measurement noise: both HNSW measurement rounds ran while the machine had other load (load average 20-145), so for
  each configuration the faster of the two rounds is reported (both rounds: `retrieval_hnsw_run1.csv`,
  `retrieval_hnsw_run2.csv`); the second round was generally slower. Doubling every HNSW number would not change the
  conclusion.

Observations:
- **Binary-only recall@10 is only 0.56-0.61** (k'=10, no rerank). The rerank is required; k' of about 100 gives 0.94-0.96.
- The first version reached only 390k QPS at 1e6: the time was not in the library scan (2 ms) but in the small early
  rounds of the exact top-k ([`negative_results.md`](negative_results.md) item 6). After the fix: 1.05M QPS (k'=10 with
  rerank). For large k' (>= 1000) the per-round sort/compaction is still the main cost (1e6 library, k'=1000: top-k 43 ms,
  rerank 16 ms, while the pure scan takes 2 ms) **(breakdown: no raw file; the 59.8 ms batch total is in `retrieval_bitcore_1M.txt`)**.
- At 1e7 the engine does 2-3e12 Hamming comparisons per second for k' <= 100 (`retrieval_bitcore_10M.txt`), below the
  5e12 of top-1, again because of the top-k maintenance cost.

```bash
python3 apps/retrieval/prepare_data.py ...                     # see apps/retrieval/DATA.md
$BUILD/retrieve $DATA/retrieval/base_10M.f32 10000000 1024 $DATA/retrieval/queries.f32 10000 $DATA/retrieval/gt_10M.i32 gpu=0 kprimes=10,15,20,30,50,75,100,150,200,300,500,1000,2000 csv=results/retrieval_bitcore.csv
python3 apps/retrieval/hnsw_baseline.py --tag 10M --lib faiss   # also --lib hnswlib, --lib flat
python3 apps/retrieval/plot_qps_recall.py                       # -> results/retrieval_qps_recall.{png,svg}
```

### 5.5 Binary ColBERT MaxSim (exhaustive late interaction), 2M-passage subset

> **Note.** The numbers below are for a **2,007,011-passage subset** of MS MARCO. Full-collection numbers (8.8M
> passages) are not yet included and will be added. The figure of about 380 QPS for the full collection that appears
> in [section 6](#6-estimates-and-published-third-party-numbers) is an **unmeasured linear extrapolation**, not a
> measurement.

Mapping: each ColBERTv2 token vector is sign-binarized to 128 bits and stored as `[b, ~b]` (256 bits), so that
popcount(q AND d) = 128 - Hamming and K=256 is exactly one `wgmma`. One document = one 128-column library tile
(128-token slots), two queries (2 x 32 tokens) = one 64-row query tile; the epilogue (row max over 128 columns, sum over
32 rows, top-k candidate buffer) is fused in registers. Code: [`../apps/maxsim/maxsim.cu`](../apps/maxsim/maxsim.cu).

Data: ColBERTv2 (`colbert-ir/colbertv2.0`) encodings of a 2,007,011-passage subset (first 2M passages + all relevant
passages of dev.small, doc_maxlen = 128, a truncation of the official default 180/220) and the 6,980 dev.small queries.
Because it is a subset, absolute MRR (0.66) is much higher than full-collection literature values (0.397); only the
relative comparison between methods on the same subset is meaningful.

**Throughput** (1 x H100, all 6,980 queries, exhaustive):

| Method | QPS |
|---|---|
| **Engine, binary MaxSim** (k = 1000 / 100 / 10, one batch of 6,980) | **1,669 / 1,689 / 1,694** (3.4e9 document scores/s; 3.5e15 bit-MAC/s) |
| Engine, batch of 64 queries (k=100) | 1,668 |
| Engine, batch of 2 queries (k=100) | 740 |
| Binary MaxSim, own Triton FP16 kernel (same GPU) | 163.9 |
| Binary MaxSim, PyTorch FP16 GEMM (same GPU) | 39.2 |
| Float MaxSim exhaustive, own Triton FP16 kernel (same GPU) | 177.1 |
| Float MaxSim exhaustive, PyTorch FP16 GEMM (same GPU) | 39.9 |

The engine is 9.5-42x the FP16 implementations on the same GPU (1,690 vs 177.1 and 39.9 QPS).

**Quality** (same subset):

| Method | MRR@10 | R@100 | R@1000 |
|---|---|---|---|
| Binary MaxSim exhaustive (engine; identical to the torch binary reference) | 0.6318 | 0.9618 | 0.9920 |
| Binary top-100 + float rerank | 0.6584 | 0.9618 | 0.9618 |
| Binary top-1000 + float rerank | 0.6584 | 0.9678 | 0.9920 |
| Float MaxSim exhaustive | 0.6584 | 0.9678 | 0.9928 |

With a float rerank of the binary top-100, MRR@10 equals float exhaustive MaxSim (0.6584): quality is not lost.
Correctness: for all 6,980 queries the top-1000 document ids and scores equal the torch reference.

Raw files: [`../results/maxsim_bitcore.csv`](../results/maxsim_bitcore.csv) (engine), [`../results/maxsim_baselines.csv`](../results/maxsim_baselines.csv)
(torch/Triton baselines, quality, rerank sweep, SciFact/FiQA sanity runs, and the published PLAID / ColBERTv2 rows,
which are marked "PUBLISHED, not measured").

```bash
$BUILD/maxsim $DATA/maxsim/enc/msmarco_2m/doc_codes.bin 2007011 $DATA/maxsim/enc/msmarco_2m/q_codes.bin 6980 k=1000 \
    ref=$DATA/maxsim/enc/msmarco_2m/results/ref_binary_top1000.bin refq=6980 csv=results/maxsim_bitcore.csv
# data preparation, torch/Triton baselines and quality evaluation: apps/maxsim/README.md (baselines.py, verify.py)
```

### 5.6 Experiments

These three are prototypes from the application survey ([`applications.md`](applications.md)). One partially holds (ORB),
one holds but is not a speed win (text near-dup), one does not hold (BitNet-style layer).

#### ORB descriptor relocalization against a whole map (robotics)

KITTI odometry sequences 00/02/05/06; each query frame has about 2000 ORB descriptors (256 bits, K=256 with no padding);
exact top-2 against all map descriptors + voting for the place. Code: [`../experiments/orb/orb_reloc.cu`](../experiments/orb/orb_reloc.cu).

| Sequence | Map descriptors | Engine latency (single frame, mean) | Engine throughput (64 frames per launch) | Comparisons/s | CPU AVX-512 brute force, 32 threads (latency) | DBoW2 bag of words, single thread (latency) |
|---|---|---|---|---|---|---|
| 00 | 2.80M | 1.59 ms | 1.28 ms/frame | 4.4e12 | 56.8 ms | 1.28 ms |
| 02 | 6.98M | 2.68 ms | 2.37 ms/frame | 5.9e12 | 140.2 ms | 1.58 ms |
| 05 | 2.20M | 1.42 ms | 1.11 ms/frame | 4.0e12 | 44.3 ms | 1.26 ms |
| 06 | 0.80M | 0.98 ms | 0.67 ms/frame | 2.4e12 | 18.1 ms | 1.17 ms |

The engine is 18-52x faster than the CPU brute force and comparable in latency to bag-of-words.

Quality (place recognition at 4 m: recall@1 / maximum recall at 100% precision / AP):

| Sequence | Engine (exact matching + voting) | DBoW2 bag of words | Exact CPU brute force | FAISS binary HNSW, efSearch=16 (descriptor recall) |
|---|---|---|---|---|
| 00 | 0.957 / 0.850 / 0.956 | 0.946 / 0.695 / 0.936 | 0.960 / 0.851 / 0.959 | 0.959 / 0.850 / 0.957 (0.81) |
| 02 | 0.805 / 0.415 / 0.792 | 0.805 / 0.659 / 0.800 | 0.805 / 0.418 / 0.792 | 0.805 / 0.470 / 0.794 (0.77) |
| 05 | 0.933 / 0.844 / 0.932 | 0.908 / 0.740 / 0.900 | 0.938 / 0.844 / 0.936 | 0.933 / 0.837 / 0.932 (0.83) |
| 06 | 0.974 / 0.929 / 0.973 | 0.952 / 0.784 / 0.947 | 0.974 / 0.929 / 0.973 | 0.974 / 0.918 / 0.973 (0.89) |

Raw files: [`../results/orb_bitcore.csv`](../results/orb_bitcore.csv) (engine timing), [`../results/orb_bitcore_radius.csv`](../results/orb_bitcore_radius.csv)
(radius-limited variant, see [`negative_results.md`](negative_results.md) item 9), [`../results/orb_baselines.csv`](../results/orb_baselines.csv)
(CPU brute force, FAISS flat, DBoW2, FAISS binary HNSW and IVF sweeps, with quality). The engine quality column is
computed by `experiments/orb/eval_gpu.py` from the engine's match output; it **has no raw file in `results/`**.

Caveats:
- The quality advantage over bag of words (maximum recall at 100% precision is 10-15 points higher on 3 of 4
  sequences, lower on sequence 02) comes from direct descriptor matching, not from exactness. The ANN baselines (FAISS
  binary HNSW / IVF, CPU 32 threads) show that at 60-89% descriptor recall the place-recognition quality is already
  almost the same as exact matching, at 1.2-3.6 ms per frame (HNSW efSearch=16). Against ANN the engine only keeps "no
  index build" and being somewhat faster.
- GPU and CPU brute force differ by <= 0.003 in the metrics because ties at equal distance are broken differently (the
  distances themselves were checked to be identical).
- Neither side does geometric verification, which is what a real SLAM system would add.
- This is a server-side use: robots do not carry an H100.

```bash
python3 experiments/orb/bow.py --threads 32     # DBoW2 baseline;   see experiments/orb/README.md and DATA.md
python3 experiments/orb/bf.py  --threads 32     # exact CPU brute force, writes bf_top2_SS.bin
python3 experiments/orb/ann.py --threads 32     # FAISS binary HNSW / IVF sweeps
$BUILD/orb_reloc $DATA/orb/data/desc_00.bin $DATA/orb/data/frame_00.u32 1400 gap=100 ref=$DATA/orb/data/bf_top2_00.bin csv=results/orb_bitcore.csv
$BUILD/orb_reloc ... radius=1 csv=results/orb_bitcore_radius.csv
```

#### Text near-duplicate detection on C4 (LLM training data)

The unchanged `allpairs` program on 1-bit MinHash signatures: first 10M English C4 documents, 5-word shingles, 1024-bit
one-bit MinHash, threshold Hamming <= 102 (the 1-bit estimate of Jaccard >= 0.8).

| Method | Configuration | Time | Recall of J >= 0.80 pairs | Recall of J >= 0.85 pairs |
|---|---|---|---|---|
| **Engine (1 x H100), exact on the signatures** | 5e13 pairs | **12.74 s** (3.92e12 pairs/s) | 1.0 (definition) | 1.0 |
| MinHash-LSH, CPU 16 threads | 14 bands x 8 rows | 2.7 s | 0.901 | 0.994 |
| same | 9 x 13 | 1.2 s | 0.632 | 0.826 |
| same | 20 x 5 | 4.7 s | 0.924 | 0.999 |
| same | 32 x 4 | 8.7 s | 0.924 | 0.999 |

The engine finds 6,727,772 pairs at Hamming <= 102; 3,945,335 after removing degenerate signatures (the J >= 0.80
ground truth). LSH time = bucketing + verification.

Raw files: [`../results/textdedup_allpairs.csv`](../results/textdedup_allpairs.csv), [`../results/textdedup_allpairs_10M.txt`](../results/textdedup_allpairs_10M.txt),
[`../results/textdedup_lsh.csv`](../results/textdedup_lsh.csv), [`../results/textdedup_recall.csv`](../results/textdedup_recall.csv),
[`../results/textdedup_lsh_48t_contended.csv`](../results/textdedup_lsh_48t_contended.csv) (an earlier 48-thread run under heavy contention, much slower; kept for reference).

Caveats:
- **The engine is not faster than LSH here**: at a high threshold LSH has very few candidates and its cost is roughly
  linear in N, while the engine is N^2. The engine's value is completeness (LSH 14x8 misses 10% and 9x13 misses 37%
  of the J >= 0.8 pairs), i.e. an exact audit. See [`negative_results.md`](negative_results.md) item 8.
- "Exact" refers to the 1-bit signatures. The LSH verification uses 32-bit MinHash; the two estimators differ near the
  threshold, so the J >= 0.80 recall figures contain estimator noise; J >= 0.85 is the clean comparison.
- LSH timings were taken on a heavily loaded machine (load average 155-228).
- About 3% of short documents have degenerate signatures (most of the 1024 buckets filled by densification); ~3000
  all-0 / all-1 signatures alone produce 2.2M Hamming = 0 false duplicate pairs (2,191,322 pairs at distance 0). 1-bit
  signatures require filtering documents with abnormal popcount first.

```bash
# signatures and LSH baseline: experiments/textdedup/README.md (minhash, minhash_lsh, run_lsh.sh, recall_vs_exact.py)
$BUILD/allpairs $DATA/textdedup/sig1bit_10M.bin 10000000 k=1024 ham=102 sample=1000000 csv=results/textdedup_allpairs.csv
```

#### BitNet-style ternary linear layer (LLM)

W in {-1, 0, +1} is split into two bit masks Wp/Wn; B-bit activations into B bit planes;
y = sum_b ±2^b (popc(x_b AND Wp) - popc(x_b AND Wn)), with subtraction and weighting fused in registers.
Code: [`../experiments/bitlinear/bitlinear.cu`](../experiments/bitlinear/bitlinear.cu). M = 65536, N = K = 2560 unless noted;
the output equals a CPU integer reference element by element in all rows.

| Weights | Activation bits | Engine MAC/s | cuBLAS FP16 MAC/s | Engine / FP16 |
|---|---|---|---|---|
| ternary | 8 | 2.78e14 | 4.29e14 | 0.65x |
| ternary | 4 | 4.81e14 | 4.26e14 | 1.13x |
| ternary | 2 | 5.19e14 | 4.27e14 | 1.22x |
| ternary | 1 | 5.23e14 | 4.27e14 | 1.22x |
| binary (±1) | 1 | 5.77e14 | 3.74e14 | 1.54x |
| binary (±1) | 8 | 3.62e14 | 4.27e14 | 0.85x |
| ternary, N=6912 | 8 | 2.64e14 | 4.38e14 | 0.60x |
| ternary, M=4096 | 8 | 2.23e14 | 2.95e14 | 0.76x |
| ternary, M=4096 | 1 | 4.47e14 | 3.00e14 | 1.49x |

For reference, the INT8 `wgmma` register-level peak is 9.71e14 MAC/s; every engine configuration is below it.
**This does not pay off**: see [`negative_results.md`](negative_results.md) item 7 for why.

Raw file: [`../results/bitlinear.csv`](../results/bitlinear.csv) (also cuBLAS FP32 columns).

```bash
$BUILD/bitlinear 65536 2560 2560 8 mode=ternary csv=results/bitlinear.csv
$BUILD/bitlinear 65536 2560 2560 1 mode=binary  csv=results/bitlinear.csv
```

---

## 6. Estimates and published third-party numbers

Nothing in this section was measured by this project.

**Estimates (not measured)**
- Binary MaxSim on the full MS MARCO collection (8.8M passages): about 380 QPS and 36 GB of GPU memory, by **linear
  extrapolation** of the 2M-subset throughput. Not measured; full-collection numbers will be added.
- Exact near-duplicate all-pairs over 1e9 documents (1-bit MinHash, K=1024) on one GPU: about one day.

**Published third-party numbers (not reproduced here)**
- `mma.sync m16n8k256` 1-bit AND on GH200: 10,276 TOPs/s (arXiv 2505.03269, Table I); the same paper's A100 figure
  4992 matches the NVIDIA data-sheet binary peak.
- PLAID ColBERTv2 on the full 8.8M-passage MS MARCO: 38.4 ms per query on a TITAN V GPU, MRR@10 0.398 (arXiv:2205.09707,
  Table 3); vanilla ColBERTv2 MRR@10 0.397. Different hardware and a 4.4x larger collection: **not directly comparable**
  with the 1,690 QPS measured here on the 2M subset. A same-machine PLAID run was attempted and not obtained
  ([`negative_results.md`](negative_results.md) item 11). These rows are also in `maxsim_baselines.csv`, marked as published.
- VAMP (CPU motion planning): tens of microseconds per trajectory on one core (published; see [`applications.md`](applications.md)).

---

## 7. Correctness verification summary

| Component | What was checked | Result | Raw file / command |
|---|---|---|---|
| `wgmma` b1 operand layout | Random / all-0 / all-1 / sparse inputs, N = 8..256, element-wise vs CPU | all equal | `$BUILD/test_layout` (no log file) |
| Engine (dense, top-1, 5 threshold modes) | 44 cases: random / all-0 / all-1 / sparse / many duplicate ties; K in {1, 7, 256, 257, 511, 768, 960, 1000, 1024, 2048}; M, N not multiples of 64/128; W = 1..4 | all element-wise equal to the CPU | [`../results/test_engine.log`](../results/test_engine.log), `$BUILD/test_engine` |
| Exact top-k | 17 cases, k = 1..1000, ordered by (distance, index), several patterns and candidate-buffer sizes | all equal to a CPU sort | [`../results/test_topk.log`](../results/test_topk.log), `$BUILD/test_topk` |
| Thermometer code | 200,000 random and extreme inputs: Hamming == L1 of quantized pixels | all equal | `$BUILD/test_thermo` (no log file) |
| CUDA-core baseline vs engine | top-1 for 5632 queries x 1e6 and x 1e7 | identical | `popc_baseline.txt` |
| Mosaic | Tensor core vs CUDA core top-1 (index + distance): 1e6 (480 frames, 979,200 tiles), 1e7 (20 frames, 112,000 tiles), 1e8 (3 frames, 16,800 tiles); vs CPU brute force recomputed from thumbnails: 30,720 / 1,280 / 192 tiles; cleaned 1e7 gallery likewise | 0 mismatches | [`../results/mosaic_check.txt`](../results/mosaic_check.txt), [`../results/mosaic_check_clean_1e7.txt`](../results/mosaic_check_clean_1e7.txt), `$BUILD/mosaic ... mode=check` |
| All-pairs fingerprints | 1e6: full CPU brute force (965,462 hits identical); 1e7 and 1e8: 1e6 random pairs recomputed + 1e6 stored hits recomputed | 0 differences | `allpairs_verify_1M.txt`, `allpairs_10M_t090.txt`, `allpairs_100M_8gpu.txt`, `allpairs_100M_1gpu.txt` |
| Image dedup | 1e6 random pairs + all stored hits recomputed on CPU (9.15M set); 2M snapshot vs CPU brute force (35,159 pairs) | 0 differences | `dedup_allpairs_full_ham40.txt`, `dedup_allpairs_full_ham64.txt`; 2M check: no raw file |
| Retrieval | recall@10 against exact float ground truth (FAISS `IndexFlatIP`); candidate-buffer overflow retries | 0 retried batches | `retrieval_bitcore_1M.txt`, `retrieval_bitcore_10M.txt` |
| MaxSim | top-1000 ids and scores for all 6,980 queries vs torch binary reference; numpy popcount recheck of scores (`apps/maxsim/verify.py`) | identical (`exact = 1`) | [`../results/maxsim_bitcore.csv`](../results/maxsim_bitcore.csv) |
| ORB | top-2 distances vs CPU brute force for all 12.51M query descriptors of the four sequences | identical (ids differ only on equal-distance ties) | `orb_bitcore.csv` (`exact = 1`) |
| Text near-dup | 1M subset: pair list vs CPU brute force; 10M: 1e6 random pairs + 1e6 stored hits recomputed | identical / 0 differences | `textdedup_allpairs_10M.txt` (1M check: no raw file) |
| BitNet-style layer | output vs CPU integer reference, element-wise | identical in every configuration | `bitlinear.csv` (`exact = 1`) |
