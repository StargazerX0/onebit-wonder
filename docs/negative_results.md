# Negative results and things that did not work

This page lists ideas that were tried (or examined) and did not work, or did not work as expected, together with the
measurements. Each item gives the idea, what was expected, what was measured (with the raw file in
[`../results/`](../results/) where one exists), and why. The measured tables of the working parts are in
[`results.md`](results.md); the engine design is in [`engine.md`](engine.md); the application ranking is in
[`applications.md`](applications.md).

Unless noted, numbers are from one NVIDIA H100 80GB HBM3 (driver 550.90.07, CUDA 12.4), K = 1024 bits, M = 5632 queries,
library sorted by popcount. Figures marked **(no raw file)** were recorded during development; their raw output is not
in `results/`.

## 0. The claim "first public 1-bit wgmma GEMM kernel"

- **Idea.** The starting assumption was that nobody had published a 1-bit GEMM using `wgmma`, and that nobody had used
  1-bit tensor cores for similarity search.
- **What was found.** A literature and code search found existing public code that uses b1 `wgmma`: the SpectralSequences
  / sseq `fp` crate (GF(2) GEMM with TMA + b1 `wgmma`), xuanzhaogao/booltn (OR-AND GEMM) and loostrum/wgmma_interface.
  1-bit tensor cores for similarity are also already used, via `mma.sync` / WMMA: NVIDIA nvMolKit (Tanimoto on
  fingerprints) and cryptanalysislib (Hamming nearest neighbours). Details in [`prior_work.md`](prior_work.md).
- **Conclusion.** The claim does not hold and is not made. What we did not find in prior work is an engine for
  Hamming/Tanimoto top-k or all-pairs built on `wgmma`/BGMMA with a fused epilogue, plus its measurements; that is the
  scope of this project.

## 1. Indexing the accumulators with a loop variable in the epilogue slow path

- **Idea.** The slow path is rarely taken, so write it as a small non-unrolled loop `for i: d[i]` to save code size.
- **Expectation.** No effect on the fast path.
- **Measured.** top-1 at 4.8e11 pairs/s, 12x slower than the same kernel without epilogue (6.2e12) **(no raw file)**.
- **Why.** A single dynamic index makes the compiler place the whole `d[64]` accumulator array in local memory, so every
  `wgmma` is surrounded by 64 register loads/stores. With the slow path fully unrolled (constant indices only) the same
  kernel reaches 4.25e12 pairs/s (recipe step 2 in [`results.md`](results.md#4-optimization-recipe)).

## 2. Software pipelining with two accumulator sets

- **Idea.** While the tensor core computes the next tile, the CUDA cores reduce the previous one: `wgmma.wait_group 1`
  lets the epilogue overlap the next group of `wgmma`, hiding the ~30% epilogue cost.
- **Expectation.** Close to the no-epilogue throughput of ~7e12 pairs/s.
- **Measured.** 2.1e11 pairs/s, 20x slower **(no raw file)**. ptxas reports C7511, "wgmma serialized due to insufficient
  register resources".
- **Why.** 2 x 64 accumulators plus the epilogue temporaries exceed the registers available to the `wgmma` pipeline, so
  all `wgmma` are serialized and registers spill. The code is kept as the `PIPE=true` template parameter of the kernel in
  `kernels/bitcore.cuh` (environment variable `BC_PIPE=1` in `bench/bench_engine.cu`), **off by default**.

## 3. One big CTA per SM with as many resident library tiles as possible

- **Idea.** W = 4 warpgroups, LG = 12 resident library tiles (213 KB shared memory), to minimize query-tile reload
  traffic (one 8 KB query tile is loaded per 12 library-tile pairs).
- **Measured.** top-1 4.25e12 pairs/s, worse than W = 1 / LG = 2 at 4.98e12 (N = 1e7). In the final kernel the
  W = 4 / LG = 12 shape gives 4.25e12 vs 4.98e12 for W = 1 / LG = 2 ([`../results/engine.csv`](../results/engine.csv)).
- **Why.** Query-tile reloads mostly hit in L2, so that traffic is not the bottleneck; several small CTAs per SM have
  lower scheduling and synchronization overhead (each step's `__syncthreads` only synchronizes 128 threads).

## 4. Scanning the library in storage order (ascending popcount)

- **Idea.** CTA i processes library group i: the simplest mapping.
- **Expectation.** Same as on random data, about 11 ms per frame (1e7-image gallery, 5600 query tiles).
- **Measured.** 22.2 ms per frame on the real gallery **(no raw file)**.
- **Why.** The library is sorted by popcount (so that |l| is nearly constant within a tile and the bound is tight). For
  real images the best match has similar brightness, i.e. similar popcount; scanning in ascending order keeps improving
  each query's current best, so the epilogue slow path fires continuously. Using a scattered order,
  `group = (blockIdx * mul) mod grid` with `mul` coprime to the grid, brings it to 11.3 ms. This is now the default.

## 5. Sizing the all-pairs hit buffer by the average hit rate

- **Idea.** Each launch (2048 library tiles x all queries) gets a hit buffer of 2.68e8 entries, far more than the average
  hit rate needs.
- **Expectation.** No overflow on the 1e8 PubChem self-join (about 5M hits per chunk on average).
- **Measured.** One chunk had more than 2.68e8 hits; 63M hits were lost (the hit count was correct, the stored list was
  incomplete: 1,887,789,506 of 1,951,224,901 stored), and the sample check was skipped. Raw output:
  [`../results/allpairs_100M_8gpu_run1_overflow.txt`](../results/allpairs_100M_8gpu_run1_overflow.txt).
- **Why.** Real data has large clusters of identical fingerprints (30,000 identical fingerprints = 4.5e8 pairs), so hits
  are extremely uneven across chunks. With a 2^30-entry buffer the run passes
  ([`../results/allpairs_100M_8gpu.txt`](../results/allpairs_100M_8gpu.txt)). A more robust fix would be to automatically
  split and re-run an overflowing chunk; this is not implemented, but the program reports any overflow
  (`overflowed_chunks` in [`../results/allpairs.csv`](../results/allpairs.csv)).

## 6. Small top-k rounds with only one CTA per library group

- **Idea.** Exact top-k first scans a few library groups to get a bound, then grows the scanned set geometrically; each
  library group is handled by one CTA, as in the main scan.
- **Expectation.** The early rounds cover a tiny part of the library and should cost almost nothing.
- **Measured.** 10,000 queries x 1e6 library, k = 10: 22 ms, of which the first three rounds (32 groups in total, 0.8%
  of the library) took 19 ms; a full scan takes only 2 ms **(no raw file)**.
- **Why.** The first rounds have only 2-24 CTAs, each walking serially through all 157 query tiles, so the 132 SMs are
  mostly idle. With `qSplit` (several CTAs per library group, each handling a slice of the query tiles, keeping about
  1000 CTAs busy) this drops from 22 ms to 6 ms, and end-to-end retrieval goes from 390k to 1.05M QPS
  ([`../results/retrieval_bitcore.csv`](../results/retrieval_bitcore.csv), k' = 10). Fixed.

## 7. A BitNet-style (ternary-weight) linear layer on the 1-bit tensor core

- **Idea.** Split W in {-1, 0, +1} into two bit masks Wp / Wn and B-bit activations into B bit planes:
  y = sum_b ±2^b (popc(x_b AND Wp) - popc(x_b AND Wn)), with subtraction and weighting fused in registers.
- **Expectation.** The 1-bit peak is 7.9x the INT8 tensor-core peak, so with low-bit activations this should clearly beat
  FP16/INT8 GEMM.
- **Measured** (M = 65536, N = K = 2560, output equal to a CPU integer reference element by element;
  [`../results/bitlinear.csv`](../results/bitlinear.csv)): ternary x 8-bit activations 2.78e14 MAC/s = 0.65x cuBLAS FP16;
  ternary x 4-bit 1.13x; ternary x 1-bit 1.22x; ±1 x 1-bit 1.54x. All below the INT8 `wgmma` register-level peak of
  9.71e14 MAC/s.
- **Why.** (1) Ternary x 8-bit needs 16 one-bit products per MAC, while 1-bit is only 7.9x cheaper than INT8.
  (2) With 1-2-bit activations throughput stops at ~5.2e14: the bottleneck becomes writing the dense M x N int32 output
  back to memory. Unlike similarity search, a linear layer's output cannot be reduced to a top-k in the epilogue.

## 8. "The engine is faster than LSH" for text near-duplicate detection

- **Idea.** Exact all-pairs on 1-bit MinHash signatures (1024 bits) of 10M C4 documents should be both faster and more
  complete than MinHash-LSH.
- **Expectation.** A dozen seconds on one GPU, versus minutes for LSH on the CPU.
- **Measured.** Engine 12.7 s (5e13 pairs, exact; [`../results/textdedup_allpairs.csv`](../results/textdedup_allpairs.csv));
  LSH bucketing + verification on 16 CPU threads takes only 1.2-8.7 s
  ([`../results/textdedup_lsh.csv`](../results/textdedup_lsh.csv), measured on a heavily loaded machine).
- **Why.** At the high threshold J >= 0.8, LSH produces very few candidates and its cost is roughly linear in N; the engine
  is N^2. The engine wins only on completeness (the 14x8 configuration misses 10% and 9x13 misses 37% of the J >= 0.8
  pairs; [`../results/textdedup_recall.csv`](../results/textdedup_recall.csv)), not on speed.
- **Another pitfall: degenerate short-document signatures.** About 3% of short documents have degenerate signatures (most
  of the 1024 buckets are filled by densification); ~3000 all-0 / all-1 signatures alone produce 2.2M Hamming = 0 false
  duplicate pairs ([`../results/textdedup_allpairs_10M.txt`](../results/textdedup_allpairs_10M.txt), distance-0 bin).
  With 1-bit signatures, documents with abnormal popcount must be filtered first.

## 9. Radius-limited exact top-k for ORB matching (initial bound = match threshold 50)

- **Idea.** Matching only needs neighbours within distance 50, so initialize the top-k bound at 50, skip the small
  bound-finding rounds, and finish in two passes over the map.
- **Expectation.** Latency at least halved.
- **Measured.** On a random synthetic map (600k descriptors) 2.7 -> 1.0 ms per frame **(no raw file)**. On real KITTI
  sequence 00 (2.8M descriptors) it is slower: 1.59 -> 3.17 ms per frame (batched 1.28 -> 2.75 ms); on sequence 02
  2.68 -> 5.79 ms ([`../results/orb_bitcore_radius.csv`](../results/orb_bitcore_radius.csv) vs
  [`../results/orb_bitcore.csv`](../results/orb_bitcore.csv)).
- **Why.** Real scenes have repetitive texture; many queries have thousands of neighbours within radius 50, the
  1024-entry candidate buffer overflows and the whole batch falls back to the normal top-k (with 64 frames per batch,
  all 49 batches fell back). The normal top-k bound tightens during the scan to the true second-nearest distance and
  leaves far fewer candidates. The radius mode is now off by default (enable with `radius=1` in `orb_reloc`). Lesson:
  optimizations tuned on synthetic data must be re-measured on real data.

## 10. Scenarios excluded at the survey stage

No code was written for these; the conclusions come from published literature plus the measured behaviour of the engine
(see [`results.md`](results.md)).

- **Voxel-bitmap collision checking for online motion planning.** One environment x many robot configurations is a
  matrix-vector product: the scan is limited by memory bandwidth and the tensor core cannot help. Sparse table lookups
  do about 3 orders of magnitude less work, and VAMP's published single-core CPU numbers plan a trajectory in tens of
  microseconds.
- **Semantic cache / KV-cache lookup / kNN-LM.** Only one query at a time; same reason as above.
- **Graph triangle counting.** The mapping is perfect, but published work (ToT, BTC-TC) already does triangle
  counting on 1-bit tensor cores; it is not new.
- Details: [`applications.md`](applications.md) and [`applications_survey.md`](applications_survey.md).

## 11. A same-machine PLAID baseline with stock colbert-ai (2M-passage subset) was not obtained

- **Idea.** Compare the exhaustive binary MaxSim against a PLAID run (the standard approximate retrieval for ColBERTv2)
  measured on the same machine, rather than only citing the paper.
- **Expectation.** Index build with colbert-ai 0.2.22 defaults (nbits = 2, doc_maxlen = 128, one GPU) in a few tens of
  minutes.
- **Measured.** The index build wrote its plan (131,072 centroids, about 1.32e8 token vectors) within two minutes and then
  spent its time in CPU k-means: iteration 0 alone took 2764 s. The build was abandoned after 68 minutes (about 8 CPU
  hours), before the full encoding and compression steps had started. No PLAID retrieval numbers were obtained.
- **Why.** Only faiss-cpu was available, so k-means with 131k centroids ran on the CPU (the process used only ~8 cores,
  and the machine had other load); the GPU held only 1.6 GB and stayed at 0% utilization. Making it work would require
  faiss-gpu or a custom GPU k-means; this was not pursued.
- **Consequence.** No PLAID numbers exist for the 2M subset. On the full collection the comparison was obtained later
  by replacing colbert-ai's k-means with a GPU implementation (item 14 below;
  [`results.md`](results.md#55-binary-colbert-maxsim-exhaustive-late-interaction-full-ms-marco-collection)).

## 12. Covering more documents with one wider `wgmma` in the variable-length MaxSim kernel

- **Idea.** The variable-length MaxSim kernel issues one `wgmma` per 16 token blocks (N <= 128). Widening N to 192 or
  256 lets one instruction cover more documents and reduces the number of instructions and operand loads.
- **Expectation.** 10-30% more throughput.
- **Measured** (full MS MARCO collection, one GPU, binary top-1000; **no raw file** for the two variants). Default:
  540.7 QPS (`maxsim_full_bitcore.csv`); the two wider variants: 544.1 and 527.9 QPS. No gain.
- **Why.** The bottleneck is the epilogue, not `wgmma`: every document needs a row max over its accumulators and warp
  shuffles for the per-query sum. The kernel runs at 2.8e15 bit-MAC/s, about 36% of the register-loop peak (7.69e15).
  A wider N only concentrates the same epilogue work and uses more accumulator registers.
- **Toolchain limit found on the way.** `ptxas` accepts any multiple of 8 for the `wgmma` N up to 64, but only
  multiples of 16 above 64 (`.m64n120k256` is rejected as an unknown modifier), so longer length classes are rounded
  up to a multiple of 16 and the extra columns are discarded.
- The number of document blocks per CTA (`LB`) was also swept: 64 / 128 / 256 / 384 gave 514 / 541 / 437 / 337 QPS
  (**no raw file**); 128 is the default.

## 13. Small-batch latency was dominated by OpenMP thread teams, not by the GPU

- **Observation.** With one query per batch the float re-rank first took 6.6 ms per query although the GPU work is
  about 0.3 ms; with 64 queries per batch on several GPUs a batch took about 2.7x longer than the scaling from one
  GPU suggested (**no raw file** for these first measurements).
- **Why.** A nested `omp parallel` in the re-rank created a new thread team on every call, and the host-side merge of
  the per-GPU results kept resizing the team on a 208-thread machine.
- **Fix (in the released code).** The inner loop runs serially below 4,096 candidates, and the merge runs serially
  below 1,024 queries and with a fixed 16 threads otherwise. Result: 7.23 ms per single query end to end on one GPU
  and 25.8 ms per batch of 64 on six GPUs (`maxsim_full_bitcore.csv`).

## 14. The PLAID index build needed three attempts and a modified colbert-ai

- **What failed.** (a) A first GPU k-means in FP32 ran out of GPU memory at 262,144 centroids; it was changed to FP16
  distances in chunks of 8,192 points. (b) While rank 0 runs k-means, the other five ranks wait in an NCCL all-reduce,
  and the default 10-minute timeout killed the job; the timeout was raised to 3 hours. (c) colbert-ai compiles C++
  extensions at run time and needs `ninja` on the PATH.
- **Consequence.** The PLAID baseline is not a stock colbert-ai run: the k-means implementation differs from faiss
  (empty clusters keep their old centroid; 12 of 262,144 were empty at the end). Its quality matches the paper
  (k = 1000: MRR@10 0.3958 vs 0.398, R@1000 0.9758 vs 0.975; `maxsim_full_baselines.csv`, `maxsim_full_prep.txt`).
- **Also not fixed.** In the fixed 128-slot mode of `maxsim2` (`fixed=1`), 6 queries overflowed their candidate
  buffer on the full collection (the buffer sizes are tuned for the variable-length mode). That mode is kept only as a
  timing baseline (`exact = 0` in its CSV row).
