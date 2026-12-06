# Prior work: 1-bit tensor cores (BMMA / BGMMA), binary GEMM, and Hamming/Tanimoto search

Compiled 2026-12-06 by web search and GitHub code search. "Opened" = we read the abstract/HTML or the
source file itself. Anything we could not open is marked. "Overlap" is relative to this project: *1-bit tensor-core similarity search / join (Hamming/Tanimoto top-k, all-pairs) using
Hopper `wgmma ... .b1.b1.and.popc` (SASS BGMMA)*.

## A. Papers and tools examined

### arXiv 2006.12608: Ahle & Silvestri, "Similarity Search with Tensor Core Units" (2020)
https://arxiv.org/abs/2006.12608 (abstract opened)
A theory paper in a TCU model (dense m x m matrix-multiply unit): JL dimensionality reduction and
similarity join get a ~sqrt(m) speedup over standard models. No 1-bit/binary tensor cores, no Hamming,
no GPU implementation; experiments are listed as future work.
Overlap: conceptual only (similarity join reduced to TCU matmul). Not 1-bit, not wgmma.

### arXiv 2508.21230: Curless & Gowanlock, "Fast and Scalable Mixed Precision Euclidean Distance Calculations Using GPU Tensor Cores" (FaSTED, ICPP 2025)
https://arxiv.org/abs/2508.21230 (abstract opened)
Brute-force Euclidean distance similarity search/self-join with FP16-32 tensor cores (FaSTED). It
improves on the authors' earlier FP64 tensor-core TED-Join and reports 2.5-51x speedups over SOTA. The
abstract does not say whether it uses Hopper/wgmma. Not 1-bit.
Overlap: same problem class (tensor-core distance join/search) but float Euclidean, not binary.

### arXiv 2505.03269: Oostrum et al., "The Tensor-Core Beamformer" (ccglib, IPDPS 2025)
https://arxiv.org/abs/2505.03269, HTML https://arxiv.org/html/2505.03269 (opened)
A complex GEMM library (ccglib) for beamforming with 16-bit and 1-bit modes. The 1-bit mode goes
through WMMA, plus inline-PTX `mma.sync` for 16x8x256. It does **not** use wgmma. The paper says:
"resulting from our use of the WMMA interface instead of WGMMA". It also says "The CUDA documentation
notes that XOR is deprecated as of the Hopper generation", "Inspecting the generated SASS assembly
reveals that the XOR operation has been removed from hardware", and "To optimize performance on
Hopper, we switch to using the AND operation."
Table I (micro-benchmark, measured / theoretical TOPs/s):

| int1/int32 | fragment | A100 | GH200 |
|---|---|---|---|
| XOR | 8x8x128   | 2465 / 4992 | 979 / 15800 (c) |
| AND | 8x8x128   | 2408 / 4992 | 3894 / 15800 (c) |
| XOR | 16x8x256  | 4942 / 4992 | 2361 / 15800 (c) |
| AND | 16x8x256  | 4942 / 4992 | **10276** / 15800 (c) |
| (float16/float32 16x16x16) | | 308 / 312 | 646 / 990 |

(c): "NVIDIA does not provide the theoretical 1-bit performance for the GH200 ... We assume it scales
from float16 the same as on the Ampere and Ada generation GPUs" (i.e. 16x fp16 dense ≈ 15.8 POPS).
On GH200 the best measured 1-bit result (mma.sync AND, 10.3 POPS) is ~65% of that assumed peak.
TOPs definition: the paper does not define ops for Table I explicitly (uncertain). The A100 peak of
4992 equals NVIDIA's binary datasheet number, which counts 2 ops per bit-MAC, so Table I is
consistent with 2*M*N*K per MMA. For the beamformer itself (Sec. IV-A) they count "useful operations"
as 8*M*N*K for complex data, and note that the AND scheme on Hopper needs 2x the tensor-core
instructions. The beamformer's 1-bit result on GH200 is 3780 useful TOPs/s (Table III). The abstract's
">3 PetaOps/s" figure is for the A100.
Overlap: 1-bit tensor-core GEMM, but not similarity search and not wgmma. The first author (Leon
Oostrum) also maintains a separate wgmma b1 wrapper (see B.3).

### arXiv 2402.13499: Luo et al., "Benchmarking and Dissecting the Nvidia Hopper GPU Architecture" (2024)
https://arxiv.org/html/2402.13499 (opened)
Table VI maps PTX to SASS on Hopper. For Binary->INT32 it lists `mma` -> `BMMA.168256.AND.POPC` and
`wgmma` -> `BGMMA.64x256x256.AND.POPC`. INT4 mma -> `IMAD.MOV.U32` (emulated), so INT4 has no wgmma.
The paper does **not** report b1 wgmma throughput: its wgmma latency/throughput tables cover only
FP16/TF32/FP8/INT8. The extended version, arXiv 2501.12084, appears to contain the same table (seen
only in a search snippet; not opened).
Overlap: confirms that BGMMA exists in SASS. No kernel, no search.

### IACR ePrint 2026/2538: Kim, Choi, Lee, Seo, "Optimizing HQC with Enhanced Parallel Binary Polynomial Multiplication on GPUs" (2026)
https://eprint.iacr.org/2026/2538 (abstract opened)
An end-to-end GPU HQC KEM. The GF(2) Toeplitz/cyclic product is mapped "onto one-bit integer (INT1)
tensor cores" (the "BMMAw" variant). It was evaluated on an RTX 4090, an RTX 3090 and a Jetson AGX Orin.
No Hopper, so it almost certainly uses mma.sync/wmma rather than wgmma. The abstract does not name
the instruction.
Overlap: a 1-bit tensor-core application (cryptography), not similarity search and not wgmma.

### chemfp (Andrew Dalke)
https://chemfp.com/ ; paper: J. Cheminform. 2019, doi 10.1186/s13321-019-0398-8 (search snippets only)
A CPU Tanimoto search toolkit (POPCNT, AVX2 popcount, BitBound pruning). It reports about 27 ms/query
for k=1000 on ChEMBL 24 (2048-bit), and notes that modern search is memory-bandwidth bound. We found no
GPU backend (moderate confidence).
Overlap: the target workload and baseline (Tanimoto top-k). No tensor cores.

### FPSim2 (ChEMBL)
https://github.com/chembl/FPSim2 (source `FPSim2/FPSim2Cuda.py` opened)
GPU Tanimoto search via a CuPy RawKernel using `__popcll(query & db)` on CUDA cores, with
popcount-bin bounds. No tensor cores.
Overlap: the target workload and a GPU baseline. Not tensor cores.

### FAISS binary indexes
https://faiss.ai/cpp_api/file/GpuIndexBinaryFlat_8h.html ; source `faiss/gpu/impl/BinaryDistance.cu` (opened)
`GpuIndexBinaryFlat` does exist (GPU brute-force Hamming k-NN). Its kernel computes
`__popc(queryTile[...] ^ vecTile[...])` on CUDA cores with fused k-selection. No tensor cores, no
mma/wmma.
Overlap: the baseline for Hamming top-k on GPU. Not tensor cores.

### Blackwell `tcgen05.mma`
Source: PTX ISA 9.5 (opened; see the PTX notes in `docs/engine.md`).
The `.kind` values are f16, tf32, f8f6f4, i8 and the block-scaled mxf8f6f4/mxf4/mxf4nvf4 (plus ti16).
There is **no 1-bit kind**. On sm_100/sm_120 the only 1-bit path is legacy `mma.sync ... .b1`
(nvMolKit explicitly enables BMMA on sm_100/103/120). An NVIDIA forum reply says engineering effort
is focused on wgmma/tcgen05 rather than extending bmma
(https://forums.developer.nvidia.com/t/implement-all-supported-matrix-shapes-for-wmma-bmma-sync/361063,
search snippet only). The throughput of b1 mma.sync on Blackwell is not known to us.

## B. Additional prior work found (most relevant first)

### B.1 NVIDIA nvMolKit: Tanimoto/cosine on BMMA tensor cores (mma.sync, not wgmma): **closest to this project**
https://github.com/NVIDIA-BioNeMo/nvMolKit (opened `src/similarity_kernels.cu`, `src/similarity_op.cuh`,
`src/utils/macros_ptx.cuh`), docs https://nvidia-digital-bio.github.io/nvMolKit/similarity.html
NVIDIA's RDKit acceleration library (repo created 2025-08). Its GPU Tanimoto and cosine similarity
(cross/all-pairs similarity matrices on packed fingerprints) use inline PTX
`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` (and `.xor.popc`). Tanimoto uses AND and
XOR counts; cosine uses AND and AND-NOT counts. It is enabled on sm_8x, 9.0, 10.x and 12.x. There is a
CUDA-core `__popc` fallback. For skinny queries it puts the query on BMMA's N axis. We saw no wgmma.
A RDKit blog post (2026-02) says v0.3 added many-to-many Tanimoto/cosine plus Butina clustering
(https://greglandrum.github.io/rdkit-blog/posts/2026-02-28-nvmolkit-clustering.html, not opened).
No paper found. We did not check whether it does fused top-k (it appears to output dense similarity
matrices; uncertain).
Overlap: **high**. This is 1-bit tensor-core Tanimoto similarity in a shipped NVIDIA library, but it
uses warp-level mma.sync (BMMA), not wgmma/BGMMA.

### B.2 FloydZ/cryptanalysislib: Hamming nearest-neighbour search on 1-bit tensor cores
https://github.com/FloydZ/cryptanalysislib/blob/master/src/nn/nn_tensor.cuh (opened)
A brute-force step of a nearest-neighbour algorithm (find pairs with wt(L[i]^R[j]) <= d) using WMMA
`bmma_sync` (m8n8k128) with XOR or AND (the distance is recovered from the weights), plus a hybrid
with `__popc` and an sm_120 `kind::mxf4` trick. It reports on an RTX 5090: AND ~1000, hybrid ~1200,
plain `__popc` ~930 Gpairs/s (n=128). Comment: "The XOR is emulated on sm_90+ (half rate of the AND)".
Overlap: **high in spirit** (Hamming-threshold join on binary tensor cores), but WMMA, not wgmma.
Code only, no paper found.

### B.3 loostrum/wgmma_interface: C++ wrapper for wgmma b1
https://github.com/loostrum/wgmma_interface (opened `include/wgmma_b1_s32.hpp`; created 2025-03)
WMMA-style fragments for `wgmma.m64nNk256.s32.b1.b1.and.popc` (A in registers, B via a no-swizzle
descriptor). Includes A/B load and accumulator store layouts. GEMM plumbing only.
Overlap: wgmma b1 building block. Not search.

### B.4 SpectralSequences/sseq `fp` crate: production wgmma.b1 GF(2) GEMM (merged PR #273, 2026-08-15)
https://github.com/SpectralSequences/sseq/pull/273 ; `ext/crates/fp/src/blas/cuda/matmul_b1.cu`,
`EXPERIMENTS.md`, `README.md` (opened)
A full Hopper kernel: TMA + 128B swizzle (K-major), producer/consumer warpgroups, setmaxnreg,
persistent grid with grouped rasterization, `m64n128k256` register-blocked strips, mod-2 reduction and
bit packing on device. Measured kernel-only on H200 NVL: ~4,100 / 7,000 / 8,500 / 9,600 "binary TOPS"
at M=K=N=4096 / 8192 / 16384 / 32768 (2*M*N*K/time; e.g. 32768^3 in 7.35 ms). It cites "a
single-warpgroup wgmma ceiling near 12,500 TOPS". The README claims "cuBLAS has no 1-bit data type,
and CUTLASS supports b1 only through Ampere's warp-level mma, not SM90's wgmma" (their claim; not
independently verified).
Overlap: a wgmma 1-bit GEMM (F2 linear algebra). Not similarity search.

### B.5 xuanzhaogao/booltn: Boolean (OR-AND) GEMM on wgmma b1 for SAT/#SAT (repo created 2026-11-13)
https://github.com/xuanzhaogao/booltn (README and `kernels/bgemm_sm90.cuh` opened)
Warp-specialized TMA (128B swizzle) kernel with two consumer warpgroups issuing
`wgmma.m64n256k256.s32.b1.b1.and.popc`. The epilogue thresholds counts (>0) into packed bits. README:
"1-bit tensor-core GEMM (wgmma .b1.and.popc) 11.66 POPS = 97.5 % of the measured instruction peak (8x
int8, 16x fp16)" on one **H100 PCIe**. That implies a measured peak of about 11.96 POPS on H100 PCIe,
consistent with 16x the PCIe fp16 dense rate. Its layout comment: "all bit-packed, little-endian within
bytes/words", A [M][K bits] and B [N][K bits], both K-major.
Overlap: a wgmma 1-bit GEMM with a thresholding epilogue (structurally close to a Hamming/Tanimoto
threshold join), but the application is SAT, not similarity search.

### B.6 Other code using wgmma b1 (GitHub code search for `b1.b1.and.popc`)
- ashvardanian/less_slow.cpp `less_slow_sm90a.ptx`: microbenchmark of
  `wgmma...m64n256k256.s32.b1.b1.and.popc` (https://github.com/ashvardanian/less_slow.cpp).
- compute-verification/verity `calibration/pouw/dc/wgmma.cuh`: b1 wgmma shapes used for calibration
  benchmarks.
- emberian/degg-research `experiments/mma-accumulator-probe`: accumulator probing with m64n128k256 b1.
- Simulators/formalizations: pantheongpu/pantheonsim (PTX parser accepts b1 wgmma, `.and` only),
  FlashGPU-Sim (`wgmma_b1_test.cu`, m64n8k256 vs CPU), AshishKumar4/nvgpu-lean (`BGMMA.64xNx256.AND.POPC`),
  Jianwen-Ding/PTX-formalization.
- ashvardanian/NumKong: has Hopper wgmma kernels for dots/spatial distances and CPU Hamming/Jaccard.
  We did **not** find a b1 wgmma path there (uncertain; only grepped two Hopper headers).

### B.7 Other 1-bit tensor-core work (not wgmma, not search)
- Li & Su, "Accelerating Binarized Neural Networks via Bit-Tensor-Cores in Turing GPUs",
  arXiv 2006.16578 (search snippet only): BNNs on Turing BMMA (XOR-popc).
- Wu et al., "Zeros can be Informative: Masked Binary U-Net ... on Tensor Cores", arXiv 2601.11660
  (abstract opened): BNN segmentation using "native binary Tensor Core BMMA instructions". The GPU and
  instruction path are not stated in the abstract.
- Hamming-search foundations without tensor cores: Norouzi et al., Multi-Index Hashing (CVPR 2012);
  the FAISS vs FENSHSES comparison (arXiv 1906.10095); GPU Tanimoto (PMC3445263, PMC4839782,
  PMC5072535); "Evaluating the Jaccard-Tanimoto Index on Multi-core Architectures" (2009). All
  CUDA-core/CPU popcount (search snippets only).

## C. Verdict

**(a) Has anyone published a wgmma-based 1-bit GEMM kernel?**
**Yes, in open-source code; we found no peer-reviewed paper.** Public wgmma `.b1.b1.and.popc` GEMM
kernels:
- SpectralSequences/sseq `fp` (merged Aug 2026): ~9.6 binary POPS on H200, with a dated experiment log.
- booltn (Nov 2026): 11.66 POPS on H100 PCIe, 97.5% of the measured peak.
- loostrum/wgmma_interface (2025).
- Assorted microbenchmarks and simulators.

On the paper side:
- Luo et al. (2402.13499) only list the BGMMA SASS mapping and do not measure it.
- The Tensor-Core Beamformer paper measured 1-bit on GH200 through WMMA/mma.sync (10.3 POPS AND) and
  names wgmma as future work.

We could not rule out a 2026 arXiv paper accompanying booltn or sseq: we found none, and booltn points to
a companion repo `booltn-gpu` that we did not open. "No peer-reviewed wgmma-b1 GEMM paper" is therefore
**likely but uncertain**.

**(b) Has anyone published 1-bit tensor-core similarity search / join?**
**Yes on pre-Hopper/warp-level BMMA (mma.sync/wmma); not found on wgmma/BGMMA.**
- NVIDIA nvMolKit computes Tanimoto and cosine similarity matrices with
  `mma.sync.m16n8k256.b1.and/xor.popc` (shipping code, no paper found).
- cryptanalysislib does Hamming-threshold nearest-neighbour search with WMMA bmma (code only).
- Ahle & Silvestri is a theory paper with no 1-bit and no implementation.
- FaSTED/TED-Join use FP16/FP64 tensor cores for Euclidean distance.
- FAISS GPU binary, FPSim2 and chemfp use CUDA-core or CPU popcount.

We found **no paper or code that does Hamming/Tanimoto top-k or all-pairs similarity join with Hopper
`wgmma ... .b1.and.popc` (BGMMA)** as of the search date. This project is therefore **not** the first 1-bit
wgmma kernel (see (a)), and it is **not** the first 1-bit tensor-core similarity search: nvMolKit (mma.sync BMMA
Tanimoto) and cryptanalysislib (WMMA Hamming nearest-neighbour search) are the closest prior work and do that on
warp-level 1-bit tensor cores. What this search did not find is a wgmma/BGMMA-based (Hopper warpgroup, TMA-fed)
1-bit similarity search / join with a fused top-k / threshold epilogue; absence from a web and code search is not
proof that none exists.

Hardware facts worth citing:
- XOR-popc is emulated on Hopper and later (Beamformer paper; cryptanalysislib comment). wgmma only
  has `.and`, so Hamming must be computed as popc(a)+popc(b)-2*popc(a&b). Tanimoto = c/(a+b-c).
- Measured b1 wgmma peak is about 12 POPS on H100 PCIe (booltn). The assumed theoretical rate on
  GH200/H100 SXM is about 15.8 POPS, i.e. 16x fp16 dense (Beamformer, footnote c). Ops are counted as
  2*M*N*K.
