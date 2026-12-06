# One-Bit Wonder

**The H100 has a 1-bit tensor core. It does one thing. Almost nobody uses it.**

That one thing is `C[i][j] += popcount(A_i AND B_j)` (PTX `wgmma.mma_async ... .s32.b1.b1.and.popc`, SASS
`BGMMA.64xNx256.AND.POPC`), and it is enough to compare bit vectors exactly at about **5 x 10^12 pairs per second
on one GPU**: 31-41x a tuned CUDA-core popcount kernel on the same card, about 63x a 104-core AVX-512 server.
One-Bit Wonder is an exact binary-similarity engine built on that instruction. This repository contains

- a **kernel** (`kernels/bitcore.cuh`) that uses it for exact Hamming / Tanimoto search over bit vectors: top-1,
  top-k and threshold joins, with the output reduction fused into registers so the `M x N` result is never written
  to memory;
- **correctness tests** against a CPU reference, **benchmarks** and **baselines** (CUDA-core popcount on the same
  GPU, AVX-512 CPU, INT8 tensor core);
- **applications** built on the kernel, each with a synthetic-data quick run and the commands for the real data.

No index, no approximation: every pair is compared.

## Headline numbers

All measured on NVIDIA H100 80GB (one GPU unless stated), K = 1024-bit vectors unless stated. Raw files are in
[`results/`](results/); full tables, commands and caveats in [docs/results.md](docs/results.md).

| what | measured | raw file |
|---|---|---|
| Exact top-1 search, 5,632 queries x 1e7 / 1e8 library | 11.3 ms / 107.7 ms = **5.0-5.2e12 comparisons/s** | `results/engine.csv` |
| vs. tuned CUDA-core `popc(a & b)` kernel, same GPU, identical results | **31-41x** (1.24-1.26e11 comparisons/s) | `results/popc_baseline.txt` |
| vs. AVX-512 VPOPCNTDQ on 104 Sapphire Rapids cores (7.97e10/s) | **~63x** | `results/baseline_cpu.csv` |
| Peak 1-bit `wgmma` rate (register loop) | 7.69e15 bit-MAC/s; 1.44x `mma.sync` b1, 57x CUDA-core popcount, 7.9x INT8 `wgmma` | `results/microbench.csv` |
| All-pairs Tanimoto >= 0.9 self-join of **100M** PubChem fingerprints (5.0e15 pairs) | **159.4 s on 8 GPUs**, 1166.5 s on one | `results/allpairs_100M_*.txt` |
| Video mosaic: 5,600 tiles per frame, exact nearest image in a gallery of 1e7 / 1e8 | 11.1 ms (90 fps) / 105.2 ms (9.5 fps); 8 GPUs at 1e8: 14.3 ms (70 fps) | `results/mosaic_demo_stats.json` |
| Near-duplicate search over 9.15M photos (256-bit pHash, 4.19e13 pairs) | 6.1 s | `results/dedup_allpairs.csv` |
| Binary embedding search + float re-rank, 1e7 x 1024-d, recall@10 = 0.993 | 98,587 QPS at batch 10,000 (FAISS HNSW on 104 CPU threads: 8,370 QPS at 0.990) | `results/retrieval_bitcore.csv`, `results/retrieval_hnsw.csv` |
| Exhaustive binary ColBERT MaxSim over all 8.8M MS MARCO passages, no index: binary top-100 + float re-rank, batched | **510 QPS** on one GPU, 2,485 on six; MRR@10 0.3991 (float exhaustive 0.3993). Same-GPU FP16 kernel: 31.8 QPS. One query at a time: 7.2 ms, the same range as PLAID on the same machine (6.5-16.1 ms) | `results/maxsim_full_bitcore.csv`, `results/maxsim_full_baselines.csv` |

Read these together with [Limitations](#limitations): the numbers are batch throughput on one hardware
generation, and several comparisons are closer than the headline suggests (LSH for near-duplicates, HNSW for
single queries, PLAID for one ColBERT query at a time).

![roofline](results/roofline.png)

Demo video (62 s): [`assets/mosaic_demo.mp4`](assets/mosaic_demo.mp4) - a video re-rendered in real time out of
8.9M photos. A shorter cut will be added.

## Quickstart (about a minute, nothing to download)

Requirements: an H100 (any `sm_90a` GPU), CUDA 12.x `nvcc`, `g++` with OpenMP. The CPU baseline needs AVX-512
VPOPCNTDQ; everything else builds without it.

```bash
git clone https://github.com/StargazerX0/onebit-wonder.git && cd onebit-wonder
make -j                         # everything into ./build   (make BUILD=/some/dir to put it elsewhere)
make test                       # layout, engine, top-k and thermometer-code tests, all compared with the CPU
build/example_top1              # minimal API example: exact top-1 of 4,096 queries in 1M random 1024-bit codes
build/bench_engine 5632 10000000 1024 all 1 2 1      # the first row of the table above
```

Expected (one H100):

```
LAYOUT TEST PASSED
ALL ENGINE TESTS PASSED
ALL TOPK TESTS PASSED
planted neighbour recovered for 4096 / 4096 queries; CPU check of 64 queries: ok
none   M=5632 N=10000000 K=1024 W=1 LG=2 sort=1 :     7.951 ms  7.083e+12 pairs/s  7.253e+15 bit-MAC/s (94.3% of 7.69e15 peak)  TMA 3702.6 GB/s
top1   M=5632 N=10000000 K=1024 W=1 LG=2 sort=1 :    11.058 ms  5.093e+12 pairs/s  5.215e+15 bit-MAC/s (67.8% of 7.69e15 peak)  TMA 2662.4 GB/s
thresh M=5632 N=10000000 K=1024 W=1 LG=2 sort=1 :    11.409 ms  4.937e+12 pairs/s  5.055e+15 bit-MAC/s (65.7% of 7.69e15 peak)  TMA 2580.5 GB/s
```

One application on synthetic data - an exact all-pairs Tanimoto join, checked pair by pair against the CPU:

```bash
build/gen_synth synth.bin 200000                       # 200k sparse 1024-bit fingerprints with planted near-duplicates
build/allpairs synth.bin 200000 num=8 den=10 verify=1  # all 2e10 pairs, Tanimoto >= 0.8, full CPU comparison
```

Every application directory has its own synthetic quick run.

## How it works, in short

- Library and queries are stored in the tensor core's shared-memory operand order, so a tile is loaded with one
  TMA bulk copy. A CTA keeps a few 128-vector library tiles resident and streams 64-vector query tiles past them.
- `kc = K/256` chained `wgmma m64n128k256` instructions leave a 64 x 128 tile of `popcount(q AND l)` in registers.
- The epilogue stays in registers: each thread takes the max of its 32 accumulators per row (about one CUDA-core
  operation per pair) and only rows that can beat a bound are examined exactly. Sorting the library by popcount
  makes that bound tight.
- Hamming distance is `|q| + |l| - 2 popcount(q AND l)`; Tanimoto thresholds become integer inequalities.

Details: [docs/engine.md](docs/engine.md). Using it from your own code: [docs/api.md](docs/api.md) and
[`examples/top1_search.cu`](examples/top1_search.cu).

## Repository layout

```
kernels/      bitcore.cuh (engine), bitcore_topk.cuh (exact top-k), bitcore_pack.h (host packing),
              wgmma_b1_gen.h, wgmma_b1_anyn.h (inline-PTX wrappers), popc_baseline.cuh (CUDA-core baseline), cpu_baseline.cpp (AVX-512)
tests/        element-exact tests against the CPU: operand layout, engine modes, top-k, thermometer code
bench/        microbenchmarks (wgmma b1 / mma.sync b1 / CUDA-core popc / INT8 wgmma), engine throughput, memory bandwidth, roofline
examples/     minimal program using the API
apps/         mosaic, allpairs, dedup, retrieval, maxsim
experiments/  orb, textdedup, bitlinear - measured experiments with mixed or negative conclusions
docs/         engine.md, api.md, results.md, applications.md, negative_results.md, prior_work.md, ...
results/      raw measurement files and plots
assets/       demo video
```

## Applications

| app | what it does | measured (1x H100 unless stated) | honest summary |
|---|---|---|---|
| [`apps/mosaic`](apps/mosaic) | every tile of every video frame -> exact nearest image in the gallery (L1 on quantised 8x8 RGB = Hamming on thermometer codes) | 1e7 gallery: 90 fps; 1e8: 9.5 fps, 70 fps on 8 GPUs; 39-42x the CUDA-core version | the 1e8 gallery is 8,948,814 real photos x 12 crop/flip variants |
| [`apps/allpairs`](apps/allpairs) | exact Tanimoto / Hamming threshold self-join of fingerprints | 1e8 PubChem ECFP4: 159.4 s on 8 GPUs, 19.4 min on one; 1.95e9 hits | 8 GPUs give 7.3x; sparse fingerprints gain nothing (dense work, no pruning) |
| [`apps/dedup`](apps/dedup) | near-duplicate images by exact all-pairs pHash-256 | 9.15M photos in 6.1 s; 153,542 duplicate groups; 50/50 sampled groups confirmed by eye | CPU LSH reaches 92% recall in 2.4 s; it is slower only near 100% recall |
| [`apps/retrieval`](apps/retrieval) | sign-binarised embeddings: exact Hamming top-k', float re-rank | 1e7: 98,587 QPS at recall@10 0.993 (HNSW, 104 threads: 8,370) | batch throughput only: small batches are bandwidth-limited and single queries have no advantage |
| [`apps/maxsim`](apps/maxsim) | exhaustive binary ColBERT late interaction with float re-rank, no index | all 8.8M MS MARCO passages: 510 QPS batched (2,485 on 6 GPUs) at MRR@10 0.3991; 16x the same-GPU FP16 kernel | batched throughput only: one query at a time it is in PLAID's latency range (7.2 ms vs 6.5-16.1 ms on the same machine); the re-rank keeps 153 GB of float vectors in host memory (PLAID index: 22 GB) |

Experiments ([`experiments/`](experiments)): exact ORB matching against a whole map (18-52x faster than CPU brute
force, but approximate CPU search gives almost the same place-recognition quality); exact near-duplicate join of
10M documents (12.7 s, but **not faster than MinHash-LSH**, which is faster and misses 8-37% of pairs); a
BitNet-style ternary linear layer (**does not pay off**: 0.65x of cuBLAS FP16).

Where the 1-bit tensor core is and is not worth using, with a ranked survey of candidate applications and three
rules of thumb: [docs/applications.md](docs/applications.md).

## Hardware and software used for all measurements

| | |
|---|---|
| GPU | 8 x NVIDIA H100 80GB HBM3 (SM 9.0a, 132 SMs); single-GPU numbers use one |
| Driver / CUDA | 550.90.07 / CUDA 12.4.131 (`nvcc -arch=sm_90a`) |
| CPU | 2 x Intel Xeon Platinum 8481C (Sapphire Rapids, 104 cores / 208 threads, AVX-512 VPOPCNTDQ), 1.8 TB RAM |
| OS | Debian, Linux 5.10 |

Raw record: `results/hardware.txt`.

## Limitations

- **Epilogue share.** At K = 1024 the fused top-1 epilogue takes about 30% of the time (7.1e12 -> 5.0e12
  comparisons/s), at K = 256 about 55%. The shorter the vectors, the more the bottleneck is output processing.
- **AND + popcount only.** Hamming needs precomputed popcounts; `wgmma` has no XOR.
- **Padding and alignment.** K is zero-padded to a multiple of 256; the library is packed in groups of 128, queries
  in groups of 64. K well below 256 wastes most of the work.
- **Dense work.** Sparse fingerprints (PubChem: 45 of 1024 bits set on average) get no benefit; indexed or pruning
  CPU methods can do less work at high thresholds.
- **Batch only.** A small query batch against a large library is limited by HBM bandwidth (about 3 TB/s), not by
  the tensor core. The retrieval and MaxSim numbers are large-batch throughput.
- **Approximate methods are often competitive.** LSH for high-similarity near-duplicates and HNSW for single
  queries are examples; the engine's selling points are exactness, no parameters and run time independent of the
  threshold, not speed at every operating point.
- **Top-k.** A candidate buffer can overflow on large blocks of identical vectors (reported; the caller retries
  with a larger buffer). For k >= 1000 the per-round compaction dominates.
- **Multi-GPU is not linear** (7.3x on 8 GPUs for the 1e8 join; 4.9x on 6 GPUs for ColBERT with re-rank) and every
  GPU holds its own slice or copy of the library.
- **ColBERT: batched, and memory-hungry.** The 510 QPS figure is batched throughput; PLAID (colbert-ai) searches one
  query at a time, and in that mode the two are in the same latency range. The float re-rank reads 153 GB of float16
  token vectors from host memory, against a 22 GB PLAID index; without it MRR@10 drops from 0.3991 to 0.3803. The
  PLAID baseline uses a replaced k-means (see [apps/maxsim](apps/maxsim)).
- **Not measured:** A100 (has 1-bit `mma.sync`, no `wgmma`), Blackwell (the PTX manual lists no 1-bit kind for
  `tcgen05`; not checked on hardware), GH200, other driver / CUDA versions, GPU graph indexes (CAGRA),
  ColPali-length documents.
- The only literature cross-check is for `mma.sync` (10,685 TOPs/s here vs. 10,276 published for GH200). For
  `wgmma`, booltn publishes 11.66 POPS on an H100 PCIe; that figure is in a different unit and has not been
  reconciled with the rate measured here.

Ideas that failed, with measurements: [docs/negative_results.md](docs/negative_results.md).

## Related work

This is not the first use of the 1-bit tensor core, nor of 1-bit `wgmma`. Details, links and retrieval dates are in
[docs/prior_work.md](docs/prior_work.md).

- **1-bit `wgmma` in public code:** the `fp` crate of SpectralSequences/sseq (matrix multiplication over F2),
  booltn (Boolean OR-AND GEMM), loostrum/wgmma_interface.
- **1-bit `mma.sync` for similarity:** NVIDIA nvMolKit (Tanimoto on molecular fingerprints), cryptanalysislib
  (Hamming nearest neighbours).
- Ahle and Silvestri, *Similarity Search with Tensor Core Units* (arXiv:2006.12608): the TCU theoretical model.
- TED-Join / FaSTED (arXiv:2508.21230): tensor-core Euclidean-distance self-joins (floating point).
- The Tensor-Core Beamformer / ccglib (arXiv:2505.03269): 1-bit `mma.sync` for beamforming, 10,276 TOPs/s on
  GH200; notes that XOR is gone on Hopper.
- INT1 tensor-core polynomial multiplication for HQC (ePrint 2026/2538).
- **Binary late interaction:** colsearch (fused MaxSim on H100 binary tensor cores with `mma.sync`, ternary
  documents x 4 query bit-planes), Bi-ColBERT (AACL-IJCNLP 2022, XNOR-popcount MaxSim on the CPU), Milvus
  `MAX_SIM_HAMMING`, Vespa (CPU Hamming MaxSim with float re-rank); PLAID for the pruned, indexed alternative.
  Details: [docs/maxsim_prior_work.md](docs/maxsim_prior_work.md).
- Popcount baselines: chemfp, FPSim2, FAISS binary indexes.

What this repository adds is the combination of `wgmma` b1 + TMA + a fused register epilogue into an exact
similarity engine (top-1, top-k, threshold joins), its measured throughput, and the applications above.

## Data and licenses

No dataset is included; each application's `DATA.md` / `README.md` has download and rebuild commands.

| data | used for | license |
|---|---|---|
| Megalith-10m (links to Flickr photos; not a face dataset) | mosaic gallery, dedup | link list MIT; photos are Flickr items marked public domain / CC0 / US government work / no known copyright |
| Big Buck Bunny clip | mosaic input video | CC BY 3.0, (c) Blender Foundation |
| PubChem CID-SMILES | all-pairs | NCBI places no restrictions on use; individual depositors may retain rights |
| Cohere msmarco-v2.1 embed-english-v3 | retrieval | Apache 2.0 |
| MS MARCO passages, ColBERTv2 checkpoint | maxsim | MS MARCO: non-commercial research use |
| KITTI odometry, C4, ORBvoc | experiments | CC BY-NC-SA 3.0; ODC-By; GPLv3 (baseline input only, not included) |

The code is MIT-licensed ([LICENSE](LICENSE)).
