# Applications of the 1-bit tensor core: survey conclusions and measured prototypes

This document gives the conclusions and the ranking. The literature details, published numbers and source
links for every candidate application are in `docs/applications_survey.md`, a web literature survey whose
numbers are labelled "published / measured by this project / estimate"; the survey itself reproduces no
third-party numbers. Every number labelled **measured** here comes from a run of this repository on one machine
(H100 80GB HBM3, driver 550.90.07; see `results/hardware.txt`), with the raw output in the `results/` file cited
next to it. Every **estimate** is labelled as such, and numbers **published by others** are marked as published
and were not reproduced.

The engine does exactly one thing: it computes the dense matrix `C[i][j] = popcount(A_i AND B_j)` over packed bit
vectors (K a multiple of 256), with a max / threshold / top-k / sum epilogue fused in registers. Hamming distance,
the ±1 dot product (K − 2·Hamming) and Tanimoto are all derived from it.

## Three rules for when this works

These three rules come from the engine measurements (`docs/results.md`) and matter more than the verdict on any
single application.

1. **It must be a genuine M×N problem.** One pass over the database moves N·K/8 bytes, and measured HBM bandwidth
   is ~3 TB/s. The 1-bit tensor core does ~7×10¹⁵ bit operations per second, so each database pass has to serve at
   least a few hundred queries (Q ≳ 300) before the tensor core becomes the bottleneck. For a single query, a good
   CUDA-core popcount kernel is already limited by memory bandwidth and the tensor core buys nothing. Measured:
   64 queries against a 1e8-vector database run at 3.2 TB/s, i.e. purely bandwidth-bound (`results/engine.csv`,
   M=64, N=1e8, K=1024: 3.99 ms for 12.8 GB).
2. **Each product may be split into at most ~7 one-bit GEMMs.** The measured 1-bit peak is 7.69e15 bit-MAC/s
   (`results/microbench.csv`) and the measured INT8 tensor-core peak is 9.71e14 MAC/s
   (`results/microbench_int8.csv`), a ratio of 7.9. If multi-bit data, split into bit planes, needs ≥ 8 one-bit
   products per useful product, plain INT8 is faster (confirmed by the BitNet prototype below).
3. **Dense brute force has to beat the index.** On problems with a high similarity threshold and a modest recall
   target, LSH and graph indexes do orders of magnitude less work. Measured on 9.15M image hashes: LSH reaches 92%
   recall in 2.4 s, the engine reaches 100% in 6.1 s (`results/dedup_lsh.csv`, `results/dedup_allpairs.csv`). The
   engine's value is "exact, no parameters, no index build time, and the same speed however loose the threshold".

Two further hardware limits:
- The 1-bit mode of `wgmma` exists only on Hopper. A100 and Jetson Orin have only the slower `mma.sync` version.
  According to the PTX documentation, Blackwell `tcgen05` has no 1-bit kind (not verified on hardware).
- Vectors with K < 256 must be zero-padded, which wastes compute.

## 1. Ranked list of applications

| # | Application | Mapping | Verdict | Basis |
|---|---|---|---|---|
| 1 | **LLM retrieval: exhaustive binary late interaction (Hamming MaxSim for ColBERT/ColPali)** | Exact (on the binarized representation) | **Works for batched search; the most promising** | Measured on the full MS MARCO collection (8.8M passages, no index): binary top-100 + float rerank at 510 QPS on one H100 with MRR@10 0.3991 (float exhaustive 0.3993), 16× the FP16 kernel on the same GPU. One query at a time it is in the same latency range as PLAID on the same machine, and the rerank needs 153 GB of float vectors in host memory. Not a new idea: see colsearch, Bi-ColBERT, Milvus, Vespa |
| 2 | **LLM retrieval: single-vector binary embeddings, first stage + rerank (RAG)** | Exact (on the binarized representation) | **Works (large batches)** | Measured: 1e7 database, recall@10 0.993 at 98,600 QPS, ~12× HNSW at similar recall (`results/retrieval_bitcore.csv`, `results/retrieval_hnsw.csv`) |
| 3 | **Robotics: exact brute-force matching of 256-bit ORB/BRIEF descriptors against a whole map (relocalization / loop closure / place recognition, server side)** | Exact, K=256 with no waste | **Partly works** | Prototype, measured: 2,000 descriptors per frame against 2.8–7.0M map descriptors, exact top-2 in 1.4–2.7 ms (18–52× CPU brute force, comparable to the DBoW2 bag of words at 1.2–1.6 ms); recall at 100% precision is higher than bag of words on 3 of 4 sequences and lower on 1 |
| 4 | LLM training-data near-duplicates / benchmark contamination audit (exhaustive 1-bit MinHash comparison) | Exact (on the signatures) | **Works, but speed is not the selling point** | Prototype, measured: 10M C4 documents, 5×10¹³ pairs in 12.7 s; production LSH configurations miss 8–37% of the J ≥ 0.8 pairs, but LSH itself takes only 1–7 s on CPU |
| 5 | Genomics: all-pairs LD r² on phased haplotypes; 1-bit MinHash genome distances | Exact | Looks viable, **no prototype** | Survey: ARCHER-LD used 512 A100s (published); estimated at hours on one GPU; r² needs a fused threshold epilogue |
| 6 | Chemical fingerprint Tanimoto, image pHash dedup | Exact | Works (measured) | 1e8-fingerprint self-join in 159 s on 8 GPUs (`results/allpairs_100M_8gpu.txt`); 9.15M images in 6 s (`results/dedup_allpairs.csv`) |
| 7 | Graph common neighbours / triangle counting (adjacency AND+popc) | Exact | Perfect mapping, but **already done by others** | ToT and BTC-TC already count triangles on 1-bit tensor cores (`mma.sync`) |
| 8 | Robotics: voxel-bitmap collision checking (robot swept volume AND environment) | Exact | **Does not work for online planning** | One environment × many configurations is a matrix-vector product (rule 1); a sparse lookup table does ~10³× less work; VAMP plans a trajectory in 0.04 ms on one core (published). Only an offline "many scenes × many edges" table might work; not built |
| 9 | LLM: linear layers of 1-bit / ternary-weight networks (BitNet b1.58 style) | Exact | **Does not work** | Prototype, measured: ternary weights × 8-bit activations reach only 0.65× cuBLAS FP16; even with 1-bit activations only 1.2–1.5× (rule 2, plus output write-back is bandwidth-bound) |
| 10 | Semantic cache / KV-cache lookup, kNN-LM | – | Does not work | Single queries (rule 1) |
| 11 | Hyperdimensional computing (HDC), iris codes, nearest codeword for error-correcting codes, binary-hash recommenders | Exact | Mappable, but problems are usually too small; not built | See the survey |

## 2. Application A (LLM): exhaustive binary ColBERT MaxSim retrieval — works for batched search

**Problem.** Late-interaction models (ColBERT, ColPali) store tens to over a thousand token vectors per document,
and score with `score(q,d) = Σ_i max_j <q_i, d_j>`. Exact scoring is expensive, so production systems use
multi-stage approximations such as PLAID (centroid pruning), or, like Vespa, binarize the token vectors and use
Hamming MaxSim (the survey quotes Vespa's published figure of ~2×10⁸ Hamming distances per second per CPU core).

**Mapping.** Taking the sign of a token vector gives 128 bits, stored as `[b, ~b]` for 256 bits in total. Then
`popcount(q AND d) = 128 − Hamming`, with no popcount correction needed; K=256 is exactly one `wgmma`, and
zero-padded token slots score 0, so they never become the max. Two queries (2×32 tokens) = one 64-row query tile.
Documents are packed by length: a document with n tokens takes ⌈n/8⌉ blocks of 8 token vectors, documents are
grouped into length classes, and each class uses a `wgmma` whose N covers whole documents. The whole epilogue stays
in registers: max over a document's columns per row, sum over the 32 rows of a query, then the same candidate
buffer as the engine's top-k. A second stage reranks the k′ binary candidates with float MaxSim (float16 vectors
gathered from host memory, FP32 SGEMM on the GPU). Code: `apps/maxsim/maxsim2.cu` (about 300 lines); the earlier
fixed-slot prototype (128 token slots per document, binary stage only) is `apps/maxsim/maxsim.cu`.

**Data.** ColBERTv2 (`colbert-ir/colbertv2.0`) encodings of the full MS MARCO passage collection: 8,841,823
passages, 596.8M token vectors (mean 67.5 per passage), doc_maxlen = 180, and the 6,980 dev.small queries. Data
preparation, baselines and quality evaluation are in `apps/maxsim/` (`README.md`, `DATA.md`).

**Measured: batched throughput** (H100 80GB; all 6,980 queries in one batch; query encoding excluded;
`results/maxsim_full_bitcore.csv`, `results/maxsim_full_bitcore_quality.txt`, `results/maxsim_full_baselines.csv`)

| Method | QPS, 1 GPU | QPS, 6 GPUs | MRR@10 | R@100 | R@1000 |
|---|---|---|---|---|---|
| Engine: binary exhaustive top-1000, no rerank | 540.7 | 3,085 | 0.3803 | 0.9026 | 0.9792 |
| **Engine: binary top-100 → float rerank** | **509.5** | **2,485** | **0.3991** | 0.9026 | – |
| Engine: binary top-1000 → float rerank | 325.9 | 939 | 0.3992 | 0.9161 | 0.9792 |
| Float MaxSim, exhaustive, our own Triton FP16 kernel | 31.8 | – | 0.3992 | 0.9160 | 0.9844 |
| Float MaxSim, exhaustive, PyTorch FP16 GEMM | 8.9 | 35.8 (4 GPUs) | 0.3993 | 0.9160 | 0.9844 |
| Binary MaxSim, exhaustive, Triton (±1 FP16) | 35.9 | – | 0.3803 | 0.9026 | 0.9792 |
| Binary MaxSim, exhaustive, CPU AVX-512 VPOPCNTDQ, 104 cores | 19.5 | – | 0.3803 | | |
| ColBERTv2 paper (published, arXiv:2112.01488) | – | – | 0.397 | – | 0.984 |

**Measured: one query at a time, against PLAID on the same machine** (one H100; PLAID = official colbert-ai
0.2.22 with nbits = 2, which searches one query at a time)

| Method | Search latency, mean / p99 | QPS | MRR@10 | R@100 | R@1000 |
|---|---|---|---|---|---|
| Engine, k′ = 10 | 6.94 / 8.13 ms | 144 | 0.3949 | – | – |
| Engine, k′ = 100 | 7.23 / 7.37 ms | 138 | 0.3991 | 0.9026 | – |
| Engine, k′ = 1000 | 10.84 / 11.74 ms | 92 | 0.3992 | 0.9161 | 0.9792 |
| PLAID k = 10, defaults | 6.5 / 9.6 ms | 154.5 | 0.3925 | – | – |
| PLAID k = 100, defaults | 9.0 / 14.0 ms | 111.5 | 0.3956 | 0.9059 | – |
| PLAID k = 1000, defaults | 16.1 / 26.4 ms | 62.1 | 0.3958 | 0.9125 | 0.9758 |
| PLAID k = 1000, ncells 8, ndocs 16384 | 31.3 / 50.1 ms | 31.9 | 0.3960 | 0.9132 | 0.9835 |

- **Batched vs one at a time.** The 510 QPS figure is batched throughput. colbert-ai has no batched search, so
  "510 vs 62–155 QPS" compares two different operating modes. One query at a time, the engine and PLAID are in the
  same latency range (6.9–10.8 ms vs 6.5–16.1 ms), with MRR@10 0.002–0.004 higher for the engine; a single query is
  bound by reading 20 GB of codes (rule 1), not by the tensor core.
- **Same GPU, FP16.** Binary top-100 + float rerank is 16× the fused FP16 Triton kernel (31.8 QPS) and 57× PyTorch
  (8.9 QPS) at the same MRR@10 to within 0.0002.
- **Quality.** Sign binarization alone costs 0.019 MRR@10 (0.3803 vs 0.3993); reranking the binary top-100 recovers
  it. Recall@1000 is capped by the binary stage (0.9792 vs 0.9844 for float exhaustive).
- **Correctness.** For all 6,980 queries the binary top-1000 (passage id + score) is element-wise identical to the
  PyTorch reference on 1, 5 and 6 GPUs; the CPU baseline returns the same lists. The float rerank computes in FP32
  on FP16 vectors and is not element-exact against an FP16 reference (MRR@10 differs by at most 0.0001).
- **Memory and build time.** No index: reading the codes takes 4 s and packing + upload 9 s. The codes take
  20.1 GB of GPU memory (9.55 GB on disk). **The float rerank keeps 152.8 GB of float16 token vectors in host
  memory**; PLAID's index is 22 GB and took 1,177.6 s to build on 6 H100s.
- **Multi-GPU.** 5.7× on 6 GPUs for the binary stage, 4.9× end to end at k′ = 100 and 2.9× at k′ = 1000: the
  host-side gather for the rerank does not scale with the GPUs.
- **Variable length.** The fixed 128-slot layout needs 36.2 GB and runs at 350.5 QPS; the length-class layout
  needs 20.1 GB and runs at 540.7 QPS.
- **PLAID caveat.** The PLAID run replaces colbert-ai's faiss k-means with a GPU Lloyd k-means in torch (only
  faiss-cpu was available) and raises a timeout; everything else is the official code, and the run reproduces the
  published quality (k = 1000: 0.3958 / 0.9125 / 0.9758 vs 0.398 / 0.913 / 0.975).
- Earlier subset run (`maxsim`, 2,007,011 passages, fixed slots, binary stage only): 1,690 QPS, 9.5× the Triton FP16
  kernel on the same GPU (`results/maxsim_bitcore.csv`, `results/maxsim_baselines.csv`).
- Not done: ColPali (~1,030 patches per page; documents above 256 token slots need a cross-tile row max).
- Limitations: at K=256 the fused epilogue dominates (2.8e15 bit-MAC/s = 36% of the register-loop peak).

**Verdict: works for batched search.** "Exhaustive binary MaxSim + a small float rerank" reaches the quality of
exhaustive float search on the full collection on one H100, at 16× the throughput of an FP16 tensor-core
implementation, with no index. It does not beat PLAID on single-query latency, and it pays for the rerank with
153 GB of host memory.

**Related work.** This is not the first binary or exhaustive late-interaction system. colsearch (open source, 2026)
already runs a fused MaxSim on H100 binary tensor cores with warp-level `mma.sync ... b1.b1.and.popc` (ternary
documents × 4 query bit-planes, corpora up to about 0.52M documents). Bi-ColBERT (AACL-IJCNLP 2022) binarizes ColBERT
tokens and scores with XNOR-popcount on the CPU; Milvus ships a `MAX_SIM_HAMMING` metric; Vespa runs Hamming MaxSim
on the CPU with a float rerank. Exhaustive float/INT8 GPU MaxSim kernels exist as well (Flash-MaxSim, TileMaxSim).
What differs here, to our knowledge: the warpgroup `wgmma` path, symmetric 1-bit × 1-bit scoring, a full MS MARCO
run with quality set against the official numbers, and a same-machine PLAID comparison. Details:
[`maxsim_prior_work.md`](maxsim_prior_work.md).

## 3. Prototype B (robotics): exact matching of ORB descriptors against a whole map (KITTI relocalization) — partly works

**Problem.** Loop-closure detection and relocalization in visual SLAM must find the keyframe in the whole map that
shows "the same place as the current frame". The ORB-SLAM family uses the DBoW2 bag of words (256-bit descriptors
quantized to ~10⁶ visual words) for approximate retrieval, because brute-force matching against all map descriptors
is considered too expensive.

**Mapping.** An ORB descriptor is exactly 256 bits = one `wgmma`, with no padding. 2,000 query descriptors per
frame × the whole map (10⁶–10⁷ descriptors): exact Hamming top-2 → matches with distance ≤ 50 vote for their map
frame → the frame with the most votes wins. Code: `experiments/orb/orb_reloc.cu` (top-2 uses the engine's exact
top-k; an opt-in "radius-bounded exact top-k" variant, `radius=1`, starts the bound at 50 and scans the whole map in
two rounds; it is described below and is off by default).

**Data and protocol.** KITTI odometry sequences 00/02/05/06 (CC BY-NC-SA 3.0, research use only), 2,000 OpenCV ORB
keypoints per frame. Map = the first S frames; queries = every frame from S+100 on; a query is positive if a map
frame lies within 4 m of its ground-truth pose. Baselines (`experiments/orb/`): DBoW2 TF-IDF/L1 retrieval
re-implemented with the ORB-SLAM2 ORBvoc vocabulary (k=10, L=6, 970K words); CPU exact brute force and FAISS
approximate nearest neighbours are in `results/orb_baselines.csv`.

**Measured** (one H100; `results/orb_bitcore.csv`; quality metrics computed with the same evaluation code as the
baselines, `experiments/orb/common.py`)

| Sequence | Map descriptors | Method | recall@1 (4 m) | Max recall at 100% precision | AP | Time per frame |
|---|---|---|---|---|---|---|
| 00 | 2.80M | DBoW2 bag of words (CPU, 1 thread) | 0.946 | 0.695 | 0.936 | 1.28 ms |
| 00 | 2.80M | **Exact matching + voting (1× H100)** | **0.957** | **0.850** | **0.956** | **1.59 ms** (batched 1.28 ms) |
| 00 | 2.80M | Same exact matching, CPU AVX-512 brute force (32 threads) | 0.960 | 0.851 | 0.959 | 56.8 ms |
| 02 | 6.98M | DBoW2 bag of words | 0.805 | **0.659** | 0.800 | 1.58 ms |
| 02 | 6.98M | Exact matching + voting | 0.805 | 0.415 | 0.792 | 2.68 ms (batched 2.37 ms) |
| 02 | 6.98M | Same exact matching, CPU AVX-512 brute force (32 threads) | 0.805 | 0.418 | 0.792 | 140.2 ms |
| 05 | 2.20M | DBoW2 bag of words | 0.908 | 0.740 | 0.900 | 1.26 ms |
| 05 | 2.20M | **Exact matching + voting** | **0.933** | **0.844** | **0.932** | 1.42 ms (batched 1.11 ms) |
| 05 | 2.20M | Same exact matching, CPU AVX-512 brute force (32 threads) | 0.938 | 0.844 | 0.936 | 44.3 ms |
| 06 | 0.80M | DBoW2 bag of words | 0.952 | 0.784 | 0.947 | 1.17 ms |
| 06 | 0.80M | **Exact matching + voting** | **0.974** | **0.929** | **0.973** | 0.98 ms (batched 0.67 ms) |
| 06 | 0.80M | Same exact matching, CPU AVX-512 brute force (32 threads) | 0.974 | 0.929 | 0.973 | 18.1 ms |

"Time per frame" is single-frame latency (GPU: pack + upload + exact top-2 + download + vote, mean over 300 frames;
bag of words: single-thread single-frame median; CPU brute force: 32-thread single-frame median). In batch mode
(32 threads) the bag of words takes 0.12–0.15 ms per frame. Most of its 1.2–1.6 ms single-frame latency is
Python/numpy overhead in the baseline implementation (the C++ vocabulary-tree transform alone takes only ~0.03 ms
per frame in batch), so "latency comparable to the bag of words" is a comparison that is unfavourable to the bag of
words; a pure C++ DBoW2 would be faster. In sequence 02, 48 of the 287 positives are revisits in the opposite
direction, which caps recall@1 for any appearance-only method at about 0.83; every method lands at ~0.80.

- **Correctness:** on all query descriptors of the four sequences (6.08M / 2.11M / 3.12M / 1.20M), the GPU top-2
  distances are element-wise identical to the CPU AVX-512 brute-force reference (`experiments/orb/orbcpu.cpp`,
  itself cross-checked against FAISS `IndexBinaryFlat`); nearest-neighbour ids differ only on distance ties. The
  0.003 quality difference between GPU and CPU brute force (0.957 vs 0.960) should come from ties being resolved
  to different map descriptors, so that votes go to an adjacent frame (the distances were checked to be identical;
  this attribution is an inference and was not verified separately).
- **Against CPU exact brute force:** for identical exact results, sequence 00 goes from 56.8 ms to 1.59 ms
  (**36×**), 02 from 140.2 to 2.68 ms (**52×**), 05 from 44.3 to 1.42 ms (31×), 06 from 18.1 to 0.98 ms (18×)
  (one H100 against 32 threads of AVX-512 VPOPCNTDQ, the latter at ~1e11 pairs/s; FAISS `IndexBinaryFlat` is
  slower still, 412 / 1,817 ms on sequences 00 / 02).
- **Approximate nearest neighbours are good enough too (a measurement that works against "exactness" as a
  selling point):** FAISS binary HNSW (CPU, 32 threads, batched) at efSearch=16 recovers only 77–89% of the exact
  descriptor matches, yet its place-recognition quality is almost the same as exact matching (sequence 00:
  recall@1 0.959 / max recall 0.850, against 0.960 / 0.851 exact), at 1.2–3.6 ms per frame; IVF with nprobe=4
  (~60% descriptor recall) is the same. In other words, the quality gain comes from "matching descriptors directly
  instead of quantizing them into visual words", **not from exactness**; voting is very insensitive to missing a
  share of the matches. The engine's remaining advantages over ANN are no index build (incremental map updates cost
  nothing) and somewhat lower time (0.67–2.4 ms batched against 1.2–3.6 ms, one H100 against 32 CPU threads).
- Quality: on 3 of 4 sequences, exact matching's max recall at 100% precision (the metric that loop closure
  actually cares about) is 10–15 points higher than the bag of words; on sequence 02 it is lower (0.415 vs 0.659:
  a few wrong frames get very high vote counts; neither side uses geometric verification). recall@1 is only 0–3
  points higher.
- Speed: 1.0–2.7 ms per frame, growing linearly with map size; the single-thread bag of words takes 1.2–1.6 ms and
  barely grows with the map, so the two are now of the same order. The engine performs 2.4–5.9×10¹² exact
  comparisons per second, below the engine's K=256 top-1 figure (8.7×10¹², `results/engine.csv`); top-2
  maintenance and host-side packing account for part of the difference.
- An optimization that did not work: starting the top-k bound at the match radius 50 ("radius-bounded top-k") cut
  latency from 2.7 ms to 1.0 ms on a random synthetic map, but was twice as slow on the real KITTI maps (3.2 ms vs
  1.6 ms): repeated texture in real scenes gives many queries thousands of neighbours within the radius, the
  candidate buffer overflows, and the whole batch falls back to recomputation. It is off by default (see
  `docs/negative_results.md`).
- Positioning: robots do not carry an H100, so this can only be a **server-side** use (cloud relocalization,
  multi-robot map merging, offline loop-closure audits), and the field is moving towards learned descriptors.

**Verdict: partly works.** Exact brute-force matching is now cheap enough to run in real time (1.6–2.7 ms per frame
for maps of 2.8–7.0M descriptors, 18–52× CPU brute force), with latency comparable to the bag of words and better
quality on 3 of 4 sequences. However, approximate nearest neighbours on the CPU (HNSW) reach almost the same
quality in similar time, the bag of words does not occupy a GPU and does not grow with the map, and on sequence 02
exact matching is worse. The advantage is not overwhelming; a real deployment would need geometric verification
on both sides before comparing again.

## 4. Prototype C (LLM data): exact all-pairs near-duplicate detection on a training corpus (C4, 1-bit MinHash) — works, but speed is not the selling point

**Problem.** Near-duplicate removal for LLM pre-training corpora (FineWeb, SlimPajama, etc.) uses MinHash-LSH: the
MinHash signature is split into b bands of r values each, and two documents become candidates if any band matches
exactly. It is probabilistic and misses pairs.

**Mapping.** 5-word shingles → one-permutation hashing (1,024 bins + optimal densification) → the lowest bit of each
bin's minimum hash (1-bit minwise hashing: P[bits equal] = (1+J)/2) → a 1,024-bit signature, where Jaccard ≥ 0.8 ⇔
Hamming ≤ 102. After that it is the all-pairs self-join of `apps/allpairs`, with no code changes at all.

**Measured** (the first 10,000,000 English C4 documents, ODC-By; signatures and the LSH baselines are in
`experiments/textdedup/`; `results/textdedup_allpairs.csv`, `results/textdedup_lsh.csv`,
`results/textdedup_recall.csv`)

| Method | Time | J_est ≥ 0.8 pairs found (degenerate documents removed) | Recall against the engine's exact list: J ≥ 0.80 / ≥ 0.85 / ≥ 0.90 |
|---|---|---|---|
| **Engine: exact Hamming on all 5×10¹³ pairs (1× H100)** | **12.7 s** (3.9e12 pairs/s) | 3,945,335 | 1 / 1 / 1 (by definition) |
| LSH 14×8 (the FineWeb/datatrove configuration) + 1,024-bin verification | 2.4 + 0.3 s (16 threads) | 3,771,486 | 0.901 / 0.994 / 0.9997 |
| LSH 9×13 (the SlimPajama configuration) + verification | 1.1 + 0.1 s | 2,583,796 | **0.632** / 0.826 / 0.946 |
| LSH 20×5 + verification | 3.8 + 0.9 s | 3,881,024 | 0.924 / 0.999 / 1.000 |
| LSH 32×4 + verification | 6.9 + 1.8 s | 3,881,277 | 0.924 / 0.999 / 1.000 |

- Correctness: on a 1M-document subset the engine's pair list is identical to CPU brute force (208 threads, 250 s);
  on the full 10M, 10⁶ sampled pairs show 0 differences.
- The engine's exact list and "LSH + 1,024-bin MinHash verification" use two different estimators (1-bit vs
  32-bit), so pairs near the threshold differ in both directions because of estimator noise (the 0.924 of 20×5 at
  J ≥ 0.80 is mainly due to this, not to LSH misses); only J ≥ 0.85 and above is a clean comparison. Measured
  estimator RMSE is 0.032 for 1-bit and 0.018 for 32-bit (`experiments/textdedup/DATA.md`).
- Degenerate documents: about 310K documents have a signature popcount far from 512 (the document is too short, so
  most of the 1,024 bins are filled by densification); ~3,000 of them have all-0 or all-1 signatures, and these
  alone produce 2.2M spurious "duplicate pairs" at Hamming 0. They were removed on both sides before comparing.
  This is an inherent weakness of 1-bit signatures on short documents.
- The machine was heavily loaded while LSH was timed (load average 100–440), so the LSH times are somewhat slow.

**Verdict.** The mapping fully works and needs no engine change, but **speed is not the selling point**: LSH
finishes in seconds on a CPU and its cost grows roughly linearly with N, while the engine is N² (1e9 documents
would take about a day on one GPU, **estimate**). The value is in the "audit" role: it gives the exact answer to how
much production configurations miss — SlimPajama's 9×13 finds only 63% of the J ≥ 0.8 pairs, FineWeb's 14×8 finds
90% (99% at J ≥ 0.85) — and in "benchmark × corpus" contamination checks (a rectangular join with small M and large
N; 1e9 documents × a few thousand benchmark items takes about 1 minute per GPU, **estimate**).

## 5. Prototype D (LLM): BitNet-style linear layer — does not work

**Mapping.** `y = W x` with W ∈ {−1, 0, +1} and x a B-bit integer: W is split into two bit masks Wp and Wn, x into B
bit planes, and `y = Σ_b ±2^b (popc(x_b AND Wp) − popc(x_b AND Wn))`. With Wp_j and Wn_j in adjacent columns they
land in adjacent accumulators of the same thread, so the subtraction and the 2^b weighting are fused in registers
and only the final M×N result is written back. Code: `experiments/bitlinear/bitlinear.cu`; its output is
element-wise identical to a CPU integer reference.

**Measured** (M = 65,536 tokens, N_out = 2,560, K_in = 2,560, the hidden size of BitNet b1.58 2B;
`results/bitlinear.csv`)

| Weights | Activations | 1-bit products per MAC | 1-bit tensor core | cuBLAS FP16 (same GPU, same shape) | Ratio |
|---|---|---|---|---|---|
| ternary | 8 bit | 16 | 2.78e14 MAC/s | 4.3e14 | **0.65×** |
| ternary | 4 bit | 8 | 4.81e14 | 4.3e14 | 1.13× |
| ternary | 2 bit | 4 | 5.19e14 | 4.3e14 | 1.22× |
| ternary | 1 bit | 2 | 5.23e14 | 4.3e14 | 1.22× |
| ±1 | 8 bit | 8 | 3.62e14 | 4.3e14 | 0.85× |
| ±1 | 1 bit | 1 | 5.77e14 | 3.7e14 | 1.54× |

The register-level peak of the INT8 tensor core is 9.71e14 MAC/s (`results/microbench_int8.csv`, excluding memory
traffic); every configuration above is below it.

**Why it does not work.** (1) BitNet b1.58 activations are 8 bit, so ternary weights need 16 one-bit products,
while a 1-bit product is only 7.9× cheaper than an INT8 one (rule 2). (2) Even with activations reduced to 1–2
bits, throughput stops at ~5.2e14 MAC/s; the bottleneck is then writing the M×N int32 outputs back to memory
(671 MB every 0.8 ms), independent of the weight bit width. The outputs of a neural-network linear layer are dense,
unlike similarity search, where the epilogue can compress the output to a top-k. The real benefit of 1-bit weights
at inference time is saving memory bandwidth (batch-1 decoding is bandwidth-bound), and that does not need tensor
cores. See also `docs/negative_results.md`.

## 6. Open directions (no prototype yet, in order of priority)

1. **ColPali / long-document MaxSim:** ~1,030 patches per page, so a document spans several tiles and needs a
   cross-tile row max (`maxsim2` handles up to 256 token slots per document); visual document retrieval is exactly where Vespa uses binary MaxSim.
2. **Phased LD r²** (1000 Genomes chr22, ~1.8M variants × 5,008 haplotypes): K = 5,120, M = N = 1.8M, pure
   AND+popcount; needs a fused "r² ≥ threshold" epilogue (an integer inequality on the popcounts). The survey
   estimates ~1.5 hours on one GPU (**estimate**; this figure is for the whole genome, ~1.2e8 variants, while chr22
   alone is ~1.2 s of compute, see `docs/applications_survey.md` §3.1); the existing binary tensor-core epistasis
   work must be cited.
3. **MAG dereplication** (1-bit MinHash all-vs-all over 10⁵–10⁶ genomes): computing the sketches is more expensive
   than comparing them, so this needs an end-to-end evaluation.
4. **Benchmark contamination audit:** the rectangular version of Prototype C; the engineering is already in place.
