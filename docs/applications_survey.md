# Applications survey: where does an H100 1-bit (AND+popcount) GEMM engine matter?

Compiled 2026-12-06. This is a literature survey based on web research only: no new measurements were run for it.
The measured prototypes that followed from it are described in `docs/applications.md`. Cross-reference
`docs/prior_work.md` for the 1-bit tensor-core kernel landscape (nvMolKit, cryptanalysislib, sseq, booltn).

Labels: **[pub]** = number quoted from the cited source (mostly abstracts, READMEs, blog posts; not
reproduced); **[proj]** = measured by this project; **[est]** = our estimate, with the arithmetic shown.
Where a summary-of-a-summary was all we could get, we say so.

## 0. Ground rules for every candidate

**Engine numbers [proj].** Peak ~7e15 bit-AND-accumulate/s; exact pairs/s with fused top-1 ~5e12 at
1024 bits and ~8.7e12 at 256 bits; ~31-41x a tuned CUDA-core popcount kernel and ~60x a 104-thread AVX-512
CPU; large scans are HBM-bound at ~3 TB/s (`docs/results.md`, `results/engine.csv`, `results/baseline_cpu.csv`).

**Derived constants [est].**
- CUDA-core popcount rate ≈ 7e15 / ~37 ≈ 1.9e14 bit-ops/s.
- H100 SXM dense INT8 = 1,979 TOPS (half the 3,958 TOPS sparsity figure on the datasheet,
  https://www.nvidia.com/en-us/data-center/h100/) ≈ 9.9e14 MAC/s. One 1-bit TC MAC is therefore
  ≈ 7e15 / 9.9e14 ≈ **7x cheaper than one INT8 MAC**: any decomposition needing more than ~7 binary GEMMs
  per useful product loses to INT8 tensor cores.
- **Roofline rule.** Scanning Q queries against N vectors of K bits moves N·K/8 bytes for Q·N·K bit-MACs,
  i.e. 8Q bit-MAC/byte. Tensor cores become the limit only when 8Q > 7e15 / 3e12 ≈ 2,300, i.e. **Q ≳ 300
  queries per database pass**; CUDA-core popcount is already HBM-bound at Q ≳ 8 (8Q > 1.9e14/3e12 ≈ 63).
  So for one query or a handful, **a good CUDA-core kernel is just as fast** (both HBM-bound), and the
  1-bit tensor core wins only on real M×N structure with both sides ≳ 10²-10³. This kills or wounds
  several candidates below.

**K granularity.** wgmma b1 has k = 256, so 128-bit vectors (binarized ColBERT/ColPali tokens) waste 50%
of the work and 64-bit SimHash wastes 75%.

**Algebra.**

| Want | How with AND+popc |
|---|---|
| Hamming | H = popc(a) + popc(b) − 2·popc(a∧b): one GEMM plus row popcounts |
| ±1 dot / Tanimoto | K − 2H / c ÷ (popc(a) + popc(b) − c) |
| Ternary {−1,0,+1} | two bit-planes (x⁺, x⁻): ternary·ternary 4 GEMMs, ternary·binary 2 |
| Unsigned / signed b-bit integers | b bit-planes each, b_w·b_a GEMMs shifted and summed (two's complement: MSB plane weighted −2^(b−1)) |
| Masked Hamming, both sides masked (iris) | 4 GEMMs: with a′ = a∧m_a, popc((a⊕b)∧m_a∧m_b) = popc(a′∧m_b) + popc(m_a∧b′) − 2·popc(a′∧b′), plus popc(m_a∧m_b) |

**Hardware future.** Blackwell `tcgen05` has no 1-bit kind (`docs/prior_work.md` §A); only legacy
`mma.sync .b1` remains on sm_100/120, so a wgmma engine is Hopper-only. Edge robots run Jetson Orin (Ampere
sm_87), which has `mma.sync` b1 (the HQC paper, ePrint 2026/2538, used INT1 tensor cores on an AGX Orin)
but no wgmma.

---

## 1. LLM / AI

### 1.1 Binary single-vector embedding retrieval for RAG (first stage + rescoring)

**Problem.** Retrieve the top-k passages for a query from 10⁷-10⁹ embeddings.

**Mapping.** Sign-binarize d-dim float embeddings to d bits (d = 512-1024). Hamming top-k is exact on the
codes. The quality is restored by rescoring k′ = 4-10× k candidates with the float or int8 query. This is
the project's single-vector retrieval benchmark (`apps/retrieval`).

**Today and bottleneck.**
- Cohere: binary keeps "90-98%" of search quality at 32x less memory ("954 GB → 30 GB"). Its BinaryVectorDB
  MIRACL table shows float32 at 460 ms, binary at 24 ms, and binary + int8 rescore at 28 ms, with scores of
  66.3 / 62.8 / 66.3 [pub; vendor; via search summary]. Sources:
  https://github.com/cohere-ai/BinaryVectorDB ,
  https://gwern.net/doc/www/txt.cohere.com/fd4ac24d83d49b2cc0c3e026f8af187838e47f23.html
- Hugging Face / mixedbread: about 92.5% retained without rescoring and about 96% with it [pub].
  https://huggingface.co/blog/embedding-quantization
- HAKARI-Bench, independent (33 models, 551 tasks), average nDCG@10 change [pub]:
  https://arxiv.org/pdf/2606.22778

  | Setting | Δ nDCG@10 |
  |---|---|
  | binary | −6.50 |
  | binary + rescore | −0.93 |
  | int8 | −1.95 |
  | int8 + rescore | −0.09 |

- Production systems use HNSW over Hamming or ANN plus rescoring: Vespa
  (https://pyvespa.readthedocs.io/en/latest/examples/billion-scale-vector-search-with-cohere-embeddings-cloud.html)
  and Azure AI Search. The bottleneck at serving time is memory, not compute. At single-query latency an
  exhaustive scan is HBM-bound: 1e8 × 1024-bit = 12.8 GB, which is ~4.3 ms per pass at 3 TB/s [est].

**Prior 1-bit TC work.** None found for embedding retrieval. FAISS `GpuIndexBinaryFlat` uses CUDA-core
`__popc` (`docs/prior_work.md`).

**Why it might not pay off.**
1. Online RAG traffic is low-batch, and by the roofline rule tensor cores beat CUDA cores only at
   Q ≳ 300 per pass.
2. Graph indexes (HNSW, CAGRA) reach high recall at sub-ms per query without touching the whole corpus.
3. Retrieval is a small fraction of end-to-end RAG latency next to LLM generation.
4. The binarization loss (−6.5 nDCG) forces a rescoring stage anyway.

The best niche is offline, batch-heavy use: building kNN graphs, dedup, or evaluation sweeps where Q is
large.

**Verdict.** Good demo, weak "important application" story. Keep it as the project's existing benchmark.

### 1.2 Binary multi-vector late interaction (ColBERT / ColPali "Hamming MaxSim")

**Problem.** Score(q, d) = Σ_i max_j sim(q_i, d_j) over query tokens q_i (≈32 for text; 20-1,000+ for
visual) and document tokens d_j (≈100-300 for text passages; 1,030 patch vectors per ColPali page).

**Mapping.** Binarize the 128-dim token vectors to 128 bits and use sim = −Hamming or 1/(1+H). A query
batch is a GEMM of [all query tokens] × [all doc tokens] (K = 128, padded to 256). The epilogue is a
*segmented max* over each document's token range, which is a per-(q_i, doc) top-1, followed by a per-doc
sum. This is structurally the engine's fused top-1, with a segment boundary.

**Today and bottleneck.**

*Vespa ColPali* [pub], https://blog.vespa.ai/scaling-colpali-to-billions/ (read through an automated summary of the page, not the full original):
- Patch vectors are 128 bits (16 bytes), 1,030 per page (about 16 KB/page).
- First phase: HNSW over Hamming, targetHits = 100 per query token. Up to 2,000 pages are reranked.
- 1,000 pages × 1,030 patches × 20 query tokens took **~100 ms on one CPU core, about 2e8 Hamming
  distances/s/core**. Hamming MaxSim is "~3.5x" (elsewhere "4x") faster than float MaxSim.
- DocVQA nDCG@5:

  | Setting | nDCG@5 |
  |---|---|
  | float-float | 52.4 |
  | binary-binary | 49.5 |
  | binary + float rerank | 51.6 |

*Vespa ColBERT embedder* [pub], https://blog.vespa.ai/announcing-colbert-embedder-in-vespa/:
- 128-dim tokens compress to 16 bytes each.
- E5 → ColBERT nDCG@10 is essentially unchanged by binarization:

  | Dataset | float | binary |
  |---|---|---|
  | trec-covid | .7939 | .8003 |
  | nfcorpus | .3434 | .3323 |
  | fiqa | .3919 | .3885 |

- Rerank cost on one CPU thread: ~23 ms per 100 docs, ~230 ms per 1,000 docs.

*Other systems:*
- ColBERTv2 paper: an early 1-bit/2-bit binarization (no residual centroids) reached MS MARCO MRR@10
  34.8/35.7 [pub, via search snippet]. https://arxiv.org/abs/2112.01488
- PLAID latency "can be up to 400 msec on CPU with single-thread execution". EMVB, which itself uses
  **bit vectors** for centroid-interaction pre-filtering, is 2.8x faster than PLAID [pub].
  https://arxiv.org/abs/2404.02805
- MUVERA reduces multi-vector retrieval to single-vector MIPS: "90% lower latency" than PLAID, "10% higher
  recall" [pub]. https://arxiv.org/abs/2405.19504

*GPU float baselines:*
- Flash-MaxSim (fused, Triton) on A100 FP16: ColPali shape (Lq = Ld = 1,024), 10,000 docs in 16.4 ms. INT8
  variant: 6.6 ms vs 8.0 ms FP16 at B = 5K [pub]. https://pypi.org/project/flash-maxsim/ ,
  https://arxiv.org/abs/2605.29517
- TileMaxSim: fused MaxSim is "memory-bound at ColBERT shapes and compute-bound at ColPali-scale query
  lengths" on H100 [pub]. https://arxiv.org/abs/2606.26439

**Estimate: exhaustive exact binary MaxSim on one H100** [est]
- *Text, MS MARCO passage (8.8M passages).* Assume ~70 tokens per passage, so ≈ 6e8 token vectors × 16 B
  = 9.6 GB. Per query with Lq = 32: 6e8 × 32 = 1.9e10 Hamming pairs.
  - Tensor core at ≤ 8.7e12 pairs/s: ≈ 2.2 ms compute vs 3.2 ms HBM, so **HBM-bound at ~300 QPS** for
    one query per pass. Sharing a pass between Q queries costs max(3.2, 2.2·Q) ms, so it becomes
    compute-bound from Q = 2 and tops out at **~450 QPS** (1 / 2.2 ms).
  - CUDA-core popcount at 1.9e14 / 128 ≈ 1.5e12 pairs/s: ≈ 13 ms per query. **TC gain ≈ 4x at Q = 1 and
    ≈ 6x when both are compute-bound** (8.7e12 / 1.5e12). This is far below the 35-40x headline because of
    the 128→256 padding and the epilogue-limited 256-bit pair rate.
  - FP16 storage of the same tokens would be 154 GB, which does not fit in one H100.
- *ColPali.* 1e6 pages × 1,030 × 16 B = 16.5 GB. One 20-token query = 2.1e10 pairs ≈ 2.4 ms compute vs
  5.5 ms HBM. Versus Vespa's 2e8/s/core, one H100 does the work of ~4e4 CPU cores of Hamming MaxSim
  (8.7e12 / 2e8). This is crude: different K, and it ignores the epilogue.

**Prior 1-bit TC work.** None found in this survey; a later, wider search found colsearch, which runs a fused
MaxSim on H100 binary tensor cores with `mma.sync` (see [`maxsim_prior_work.md`](maxsim_prior_work.md)). Searches tried: "binary ColBERT tensor core", "Hamming MaxSim GPU",
"late interaction MaxSim kernel GPU", "binary token embeddings late interaction". GPU MaxSim kernels found
(Flash-MaxSim, TileMaxSim, erikkaum/maxsim) are FP16/INT8/PQ only. EMVB and Vespa use CPU bit ops.

**Why it might not pay off.**
1. Binarization costs quality. It is small in Vespa's tables (−0.8 nDCG@5 after rerank on DocVQA; noise on
   BEIR subsets), but the ColBERTv2 paper's old binarization lost several MRR points.
2. MUVERA, PLAID and EMVB already make CPU multi-vector retrieval fast enough for many deployments.
3. Text-ColBERT shapes are memory-bound, which caps the TC gain over a CUDA-core kernel at ~4x per single
   query.
4. The 128→256 padding wastes half the tensor core.
5. The segmented-max epilogue needs per-document token offsets. That is a new epilogue, not the existing
   top-1.

**Verdict. Strongest LLM candidate.**
- The literature supports it: binary Hamming MaxSim is in production (Vespa), the quality loss is
  documented as small, the compute is genuinely M×N, and no 1-bit tensor-core implementation exists.
- The killer framing is "exhaustive, index-free, exact-on-codes late interaction over a whole corpus that
  only fits in HBM because it is binary".

### 1.3 Training-data near-duplicate detection, contamination and memorization checks

**Problem.** Find near-duplicate documents in 10⁹-10¹⁰-document corpora, or find training documents close
to benchmark items.

**Mapping.**
- *SimHash* (Charikar): f-bit fingerprints compared by Hamming. A direct fit, but f = 64 means 75% padding
  waste at K = 256.
- *1-bit (b-bit) minwise hashing* (Li & König): keep the lowest bit of each of K minhashes. P(bits equal)
  ≈ C₁ + (1 − C₂)·R, which is ≈ (1 + R)/2 for large sparse sets. So R̂ comes from K − Hamming, a direct AND+popc
  fit. b = 1 costs at most ~3x variance at R ≈ 0.5, which is still a "≥ 21.3x" storage win over 64-bit
  hashes [pub]. https://arxiv.org/abs/0910.3349
- b > 1 bit values need one-hot coding (2^b bits per sample) for equality counting via AND.

**Today and bottleneck: LSH banding, i.e. hash joins rather than dense comparisons.**
- FineWeb: 5-grams, 112 hashes = 14 bands × 8, deduplicated per snapshot [pub].
  https://arxiv.org/abs/2406.17557
- RefinedWeb used ~9,000 hashes [pub, via FineWeb].
- SlimPajama: datasketch MinHashLSH, Jaccard 0.8, 13-grams, ~1.4 TB peak RAM, 1210B → 627B tokens [pub].
  https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama
- NeMo Curator GPU fuzzy dedup on 4.5 TB RedPajama: 37 h on 20 CPU nodes → ~3 h on 4 DGX A100 nodes [pub].
  https://developer.nvidia.com/blog/curating-trillion-token-datasets-introducing-nemo-data-curator/
- SEDD/FED: 1.2T tokens deduplicated in 3 h on 32 V100s, up to 7.8x faster than NeMo Curator [pub].
  https://arxiv.org/abs/2501.01046
- LSHBloom: 12x faster and 18x less disk than MinHashLSH on peS2o [pub]. https://arxiv.org/abs/2411.04257
- Google's 8B-page crawl: 64-bit SimHash with k = 3, using permuted-table lookups [pub].
  https://www.www2007.cpsc.ucalgary.ca/papers/paper215.pdf
- ROOTS: SimHash with Hamming threshold 4 [pub]. https://arxiv.org/pdf/2303.03915
- Contamination: n-gram overlap is the norm. For paraphrased contamination, LLM-Decontaminator uses
  embedding top-k plus a GPT-4 judge, and found 8-18% of HumanEval overlapping in RedPajama-1T and
  StarCoder-Data [pub]. https://arxiv.org/abs/2311.04850

**Estimate: dense all-pairs global dedup** [est]
- 1e9 docs: 5e17 pairs.
  - At 1024-bit 1-bit-MinHash (5e12/s): ≈ 1e5 s ≈ 28 h per H100.
  - At 64-bit SimHash padded to 256 (8.7e12/s): ≈ 16 h.
- That is comparable to, or worse than, what LSH pipelines already do on clusters, and LSH does not
  scale quadratically.

**Estimate: dense "queries × corpus" check** (contamination, memorization audit, LSH-recall audit) [est]
- 1e5 benchmark items × 1e9 docs = 1e14 pairs: ≈ 20 s compute at 1024 bits. The corpus pass is
  1e9 × 128 B = 128 GB ≈ 43 s at HBM speed.
- So **~1 minute per H100 per 10⁹-doc shard, exact on the sketches.** This is useful, but a CPU LSH
  query is also cheap.

**Prior 1-bit TC work.** None found. Searches tried: "GPU SimHash all-pairs hamming", "tensor core MinHash",
"GPU near-duplicate hamming". NeMo Curator, SEDD and LSHBloom are hash/bucket based.

**Why it might not pay off.**
1. The incumbent algorithm (LSH banding) is not an N×M comparison, so the engine's strength does not apply
   to global dedup.
2. The real costs are hashing/shingling and I/O. SEDD's biggest gain was "MinHash signature generation, up
   to 375x".
3. FineWeb found per-snapshot dedup better than global, which shrinks N.

What remains are niches:
- Dense audit of LSH false negatives.
- Exact threshold joins inside LSH buckets or SemDeDup-style clusters.
- Contamination scans against many benchmarks at once.

**Verdict.** The literature partly undermines the "large-scale dedup" pitch. Reframe the prototype as
*exhaustive contamination and near-dup audit* (Q = 10⁴-10⁵ eval items × 10⁹ docs). There the M×N
structure is real and the result is exact on the sketch. It cannot claim to beat NeMo Curator at global
dedup.

### 1.4 Semantic cache / KV-cache lookup

**Semantic cache** (embed the prompt, ANN over cached prompts, return the cached answer above a threshold):
GPT Semantic Cache reports 61.6-68.8% hit rates [pub] (https://arxiv.org/html/2411.05276v3); GPTCache uses
Milvus (https://aclanthology.org/2023.nlposs-1.24.pdf); embedding computation dominates overhead [pub]
(https://arxiv.org/html/2503.17603v1). Caches hold 10⁴-10⁷ entries and queries arrive one at a time: the
Q = 1 regime, HBM-bound and tiny. **No fit.**

**Hashed attention (KV token selection)** is closer. HashAttention maps keys/queries to learned 32-bit
signatures and picks pivotal tokens by Hamming: 16x token reduction with "minimal quality loss", attention
latency down up to 4.3x in GPT-FAST [pub] (https://arxiv.org/abs/2412.14468). HATA does the same with XOR +
bitcount + top-k (https://arxiv.org/abs/2506.02572). Problems: signatures are 32-128 bits (far below
K = 256); in decode each head has 1 query (a few under GQA) against L keys, a GEMV where wgmma's M = 64
minimum is mostly empty; prefill / batched speculation gives larger M, but then dense FlashAttention is
compute-efficient anyway. Prior 1-bit TC work: none found. **Verdict: poor fit.**

### 1.5 kNN-LM / large-vocabulary retrieval

kNN-LM stores one key per training token (WikiText-103: ~103M 1024-dim float keys, FAISS); Efficient-kNN-LM
gets ≤ 6x by pruning/adaptive retrieval [pub] (https://arxiv.org/abs/1911.00172 ,
https://arxiv.org/abs/2109.04212). Mapping would be binarized keys + per-token Hamming search batched across
sequences. No paper found that binarizes kNN-LM keys (searches: "kNN-LM binary hashing keys", "binarized
kNN-LM"); feature reduction is reported to hurt (kNN-MT paper, https://arxiv.org/pdf/2204.06175), and the
method has fallen out of favour. **Verdict: speculative; skip.**

### 1.6 1-bit / ternary weight networks (BitNet b1.58, XNOR-Net, BNNs)

**Mapping.** Weights in {−1, 0, +1} take 2 bit-planes. Activations stay 8-bit in BitNet b1.58: the GPU
kernel is W2A8 / W1.58A8, and "these methods retain 8-16-bit activations" [pub].
https://arxiv.org/pdf/2504.12285 , https://arxiv.org/pdf/2611.26657

Arithmetic per useful MAC on H100 [est]:

| Weights × activations | Binary GEMMs needed | Effective rate | vs INT8 tensor core (9.9e14 MAC/s) |
|---|---|---|---|
| Ternary × signed int8 | 2 × 8 = 16 | 7e15 / 16 = 4.4e14 MAC/s | **0.44x (loses)** |
| Ternary × 4-bit (BitNet a4.8 style) | 8 | 8.75e14 | **0.88x (loses)** |
| Ternary × binary ±1 | 2 (+ row sums) | 3.5e15 | 3.5x |
| Binary ±1 × binary ±1 (XNOR-Net / BNN) | 1 (+ popcounts) | 7e15 | **7x** |

- LLM decode is a memory-bound GEMV in any case. Microsoft's W2A8 GPU kernel is a GEMV giving 1.27-1.38x
  over BF16 on A100 [pub]. https://raw.githubusercontent.com/microsoft/BitNet/main/gpu/README.md
- Low-bit weights help through bytes, not through tensor-core ops.

**Prior binary TC work (plenty).**
- BNNs on Turing BTC (Li & Su). https://arxiv.org/abs/2006.16578
- APNN-TC: arbitrary precision via int1 AND/XOR on Ampere, >4x latency reduction for W2A8 vs FP32 [pub].
  https://arxiv.org/abs/2106.12169
- ABQ-LLM: arbitrary-bit LLM GEMMs built from binary TC ops, 1.6x over SmoothQuant at W2A8 on LLaMA-7B
  [pub]. https://arxiv.org/abs/2408.08554
- Masked binary U-Net (`docs/prior_work.md` B.7).

**Why it does not pay off.**
1. Real LLM-quality 1-bit models keep multi-bit activations, and at ≥ 8 bit-plane products INT8 tensor
   cores are faster on H100.
2. Fully binary (W1A1) networks lose substantial accuracy.
3. Decode is bandwidth-bound.
4. The novelty is low.

**Verdict: undermined; not worth a prototype on this evidence.** (A prototype was later built anyway and
confirmed this: see Prototype D in `docs/applications.md` and `results/bitlinear.csv`.)

### 1.7 Hyperdimensional computing (HDC) classification / associative memory

**Mapping.** Nearest class prototype in Hamming space over D ≈ 10,000-bit hypervectors (K = 10,240 fits
perfectly). **Problem:** C is typically 10-100 classes, so queries × classes is a very skinny GEMM, and
encoding (binding/bundling, projections) dominates; HDTorch accelerates exactly the bit-packing and
bit-summation steps on GPU [pub] (https://arxiv.org/abs/2206.04746); hardware HDC targets CAM/in-memory
search (https://arxiv.org/html/2504.14020v3). Robotics HDC (Neubert et al.) aggregates descriptors for place
recognition with a "20% improvement" in average performance [pub]
(https://openaccess.thecvf.com/content/CVPR2021/papers/Neubert_Hyperdimensional_Computing_as_a_Framework_for_Systematic_Aggregation_of_Image_CVPR_2021_paper.pdf),
using real/bipolar vectors and small databases. Prior 1-bit TC work: none found ("tensor core
hyperdimensional associative search"). **Verdict:** clean mapping, no compute bottleneck. The exception is
search over very large item memories (e.g. HDC-encoded genomes, HyperGen,
https://docs.rs/crate/hyper-gen/latest), which folds into §3.2.

### 1.8 Bloom filters, bitmaps and itemset mining

popc(A∧B) of two Bloom filters/bitmaps estimates or computes intersection size; many-vs-many is a direct
GEMM (same math as §3.2 and chemistry). **Frequent itemset mining:** support of {i, j} = popc(T_i ∧ T_j) over
transaction bitmaps, so all pair supports are exactly the Gram matrix TᵀT with K = #transactions. GPU
Eclat/Apriori already count supports with bitmaps + CUDA-core popcount: GPApriori up to 100x on a Tesla T10
[pub] (https://www.cse.sc.edu/~jbakos/assets/papers/cluster11_paper_2.pdf), Frontier Expansion
(https://cse.sc.edu/~jbakos/assets/papers/jsuper13_paper.pdf), gpuDCI
(https://www.dsi.unive.it/~orlando/PUB/gpudci2012.pdf). Higher-order itemsets need pre-ANDed bitmaps,
which is what epistasis codes do on tensor cores (§3.1). Real data is sparse (BatMap,
https://arxiv.org/abs/1102.1003) and the area is stagnant. **Verdict:** exact fit, low importance; a cheap
side demo at most.

---

## 2. Robotics

### 2.1 Binary descriptor matching (ORB/BRIEF/BRISK/AKAZE) for SLAM, relocalization and place recognition

**Problem.**
- Frame-to-frame / frame-to-map matching: ORB-SLAM2 uses `nFeatures` 2,000 for KITTI and 1,000 for EuRoC
  [pub, config files].
  https://raw.githubusercontent.com/raulmur/ORB_SLAM2/master/Examples/Stereo/KITTI00-02.yaml ,
  https://raw.githubusercontent.com/raulmur/ORB_SLAM2/master/Examples/Monocular/EuRoC.yaml
- Loop closure / relocalization against all keyframes.
- Large-scale place recognition / map merging over 10⁴-10⁶ images.

**Mapping.** 256-bit ORB/BRIEF gives K = 256 exactly (no padding); 512-bit for BRISK/FREAK/AKAZE-MLDB.
Brute-force kNN with ratio test = fused top-2 per query descriptor. Cross-check = top-1 in both directions.

**Today and bottleneck.**
- *Per-frame matching is tiny.* 1,000 × 1,000 × 256 = 2.6e8 bit-MACs ≈ 40 ns of tensor-core time [est].
  Kernel launch latency dominates.
  - NVIDIA's PVA (Jetson) brute-force matcher does 256-bit BRIEF 1,024×1,024 in 1.02 ms per VPU core
    [pub]. https://docs.nvidia.com/pva/solutions/0.5.0/impl/operator/bruteforcematcher.html
  - An ORB (CUDA) matcher takes ~2.6-2.7 ms per pair on desktop RTX and ~22 ms on Orin Nano [pub, from a
    benchmark summary]. https://arxiv.org/pdf/2609.25688
  - FastTrack moves ORB-SLAM3 tracking/stereo matching to GPU for up to 2.8x end-to-end [pub].
    https://arxiv.org/abs/2509.10757
- *Loop closure uses a vocabulary tree, not brute force.*
  - DBoW2: ~3 ms to compute a BoW vector, ~5 ms to query a 19,000-image database (BRIEF, CPU) [pub,
    README via search]. https://github.com/dorian3d/DBoW2
  - The ORB-SLAM2 vocabulary has ~1M words, 6 levels × 10 branches [pub, via search].
  - DBoW2's recall at 100% precision can be very low: 0.0113 on New College in the BoWG comparison [pub].
    https://arxiv.org/pdf/2510.22529
  - HBST, a Hamming binary search tree for VPR, has logarithmic search [pub]. https://arxiv.org/abs/1802.09261
- *Modern VPR* has largely moved to learned global descriptors (NetVLAD-family float vectors), which
  weakens the binary-descriptor story.

**Estimate: exact brute-force relocalization on one H100** [est]
- Query frame of 1,000 ORB × map of 1e4 keyframes × 1,000 = 1e7 descriptors → 1e10 pairs.
- ≈ 1.2 ms at 8.7e12 pairs/s. The map is 320 MB, so ≈ 0.1 ms of HBM.
- On a 104-thread CPU it would take ~70 ms (60x ratio).
- **Exact, index-free relocalization against a 10-million-descriptor map in ~1 ms.** A 10⁶-keyframe
  city-scale map (1e9 descriptors, 32 GB) would be ~115 ms per query frame.

**Prior 1-bit TC work.** None found. Searches tried: "binary descriptor matching tensor cores", "ORB
hamming tensor core", "CUDA brute force hamming matcher". CLATCH uses a custom CUDA-core Hamming matcher
(https://arxiv.org/abs/1609.03986). OpenCV's `cuda::DescriptorMatcher` and FAISS binary are CUDA-core.

**Why it might not pay off.**
1. Robots do not carry H100s. Jetson Orin has `mma.sync` b1 but not wgmma, so the on-robot version would
   be a different kernel.
2. Per-frame matching is latency-bound, not throughput-bound.
3. Vocabulary trees are "good enough" for many systems.
4. The research frontier is learned descriptors: SuperPoint/LightGlue, global VPR.

The real H100 use case is **server-side**: cloud relocalization services, multi-session or multi-robot
map merging, and offline SfM / exhaustive loop-closure verification, where M×N is genuinely large.

**Verdict.** Plausible and novel, but the "importance" argument must be made for server-side mapping. The
best experiment is exact brute force vs DBoW2 on recall at 100% precision plus latency. Brute force
removes vocabulary-quantization misses, and DBoW2's low recall numbers above suggest headroom.

### 2.2 Occupancy-grid / voxel-bitmap collision checking for planning

**Mapping.** Robot swept volume (per configuration or per roadmap edge) as a voxel bitmap R_e, and the
environment as a bitmap E. Collision ⇔ popc(R_e ∧ E) > 0, and the count doubles as a penetration score.
- Amazon patent US10668621 ANDs "movement voxel maps" with an area voxel map [pub].
  https://patents.google.com/patent/US10668621
- The Duke / Realtime Robotics planning chip precomputes per-edge swept volumes and checks them against
  voxelized obstacles in hardware [pub]. https://cs.brown.edu/people/gdk/pubs/plan_chip.pdf
- The multi-tendon planner packs 4×4×4 voxel blocks in 64-bit words for AND tests: 27.6x faster voxel
  collision, plans at 14.8 Hz [pub]. https://arxiv.org/abs/2211.16452

**Today's state of the art (CPU SIMD and GPU, not voxels).**
- VAMP (spheres, AVX2): median RRT-Connect **0.04 ms Panda, 1.12 ms Fetch, 2.32 ms Baxter** on one Ryzen 9
  7950X core (MotionBenchMaker) [pub]. https://arxiv.org/abs/2309.14545 ,
  https://github.com/KavrakiLab/vamp (Apache-2.0)
- CAPT point-cloud collision: **9.89 ns per query** vs 309 ns nanoflann and ~10 µs OctoMap, with
  end-to-end planning from a depth image in ~7 ms [pub]. https://arxiv.org/abs/2406.02807
- cuRobo: 7,000+ collision-free IK queries/s, motion generation ~50 ms [pub]. Apache-2.0.
  https://arxiv.org/abs/2310.17274 , https://github.com/NVlabs/curobo
- cuRoboV2: ESDF at 20 mm voxels [pub, via search]. https://arxiv.org/abs/2603.05493
- Isaac ROS ESDF default: 2 m cube at 5 cm [pub]. https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_cumotion/isaac_ros_esdf_visualizer/index.html
- pRRTC (GPU RRT-Connect built on VAMP-style checking): up to 10x over the state of the art [pub].
  https://arxiv.org/abs/2503.06757
- GPU-Voxels (FZI): we could not find published checks/s numbers.

**Estimate** [est]
- A 2 m workspace at 2 cm gives 100³ = 1e6 voxels: K = 1e6 bits = 125 KB per bitmap.
- A single environment is N = 1, a **GEMV**. Streaming precomputed swept-volume bitmaps from HBM caps
  throughput at 3e12 / 1.25e5 ≈ 2.4e7 edge checks/s, and tensor cores are idle.
- A swept volume touches only ~10³ voxels (the patent estimates a mean of ~2,000). A sparse "voxel →
  edges" inverse index does ~10³ lookups instead of 10⁶ bit-ANDs. This is the dynamic-roadmap idea of
  Leven & Hutchinson (IJRR 2002, https://faculty.cc.gatech.edu/~seth/ResPages/pdfs/LevHut02a.pdf), and it
  beats dense AND by ~10³x in work.

Dense M×N appears only in:
- (a) **Many environments × many edges.** Offline dataset generation for learned planners or policies,
  feasibility pre-checks across thousands of scenes.
- (b) **Robot A edges × robot B edges.** Multi-arm mutual swept-volume exclusion tables, cf. VAMP-MR
  (https://arxiv.org/abs/2607.13478).
- (c) **Edges × object-pose library.** E.g. a bin of candidate object placements.

In those cases: 1e4 edges × 1e4 scenes × 1e6 bits = 1e14 bit-MACs ≈ 14 ms [est]. That is a complete
collision table, exact at voxel resolution. A sparse approach would still need ~1e8 × 1e3 = 1e11 lookups,
~0.1-1 s on GPU [est, assuming 1e11-1e12 random lookups/s].

**Prior 1-bit TC work.** None found. Searches tried: "GPU voxel collision bitwise AND popcount", "swept
volume voxel tensor core", "GPU-Voxels collision bit vector".

**Why it might not pay off.**
1. Online single-scene planning is already microseconds on a CPU (VAMP/CAPT). A GPU kernel launch costs
   more than an entire VAMP plan.
2. Voxel bitmaps are dense and mostly empty, so sparse indexes win.
3. Voxelization loses fidelity. The sphere and ESDF methods are continuous.
4. Precomputed swept volumes only work for fixed roadmaps.

**Verdict.** The literature **undermines the online planner pitch.** Only the multi-scene or
multi-robot exclusion-table framing survives. A prototype would have to compare against a sparse inverse-index
GPU kernel and against VAMP, not against a naive dense loop.

### 2.3 Point-cloud / voxel overlap for scan matching and global localization; 2.4 HDC for robotics

Correlative scan matching scores a pose by summing occupancy-grid lookups at the transformed scan points.
Olson's real-time CSM has multi-resolution CPU and GPU versions, and M3RSM is exact with ~10x speedups [pub]
(https://april.eecs.umich.edu/pdfs/olson2015scanmatch.pdf). Cartographer uses branch-and-bound over
precomputed max-grids for real-time 2D loop closure
(https://research.google/pubs/real-time-loop-closure-in-2d-lidar-slam/). As AND+popc, each candidate pose
needs its own rasterized scan bitmap against N = 1 map: a GEMV again, unless many scans are localized
against many submaps at once (multi-robot global localization, submap-overlap matrices). The scan is ~10³
points, so sparse lookups beat dense ANDs, and B&B prunes most poses. Prior 1-bit TC work: none found.
**Verdict: poor fit**; submap-vs-submap overlap matrices are a weak niche. HDC for robotics: see §1.7
(small databases, not compute-bound).

---

## 3. Genomics and other sciences

### 3.1 GWAS: LD r², kinship, epistasis

**LD r² all-pairs.**
- *Phased haplotypes* (0/1 per haplotype, K = 2 × samples bits per variant): n_AB = popc(a∧b) and r² is
  exact from n_AB, n_A, n_B, n. **One AND-GEMM per pair: a perfect fit.**
- *Unphased dosage 0/1/2*: planes g≥1 and g=2 give 4 GEMMs, plus missingness masks. Advantage over INT8
  tensor cores (dosage fits int8) ≈ 7/4 ≈ 1.75x [est].
- PLINK stores 2-bit genotypes and evaluates LD and distances with popcounts [pub].
  https://arxiv.org/abs/1410.4803 ; https://www.cog-genomics.org/plink/2.0/ld (`--r2-phased`,
  `--r2-unphased`, default `--ld-window-r2` 0.2)

**Today.**
- ARCHER-LD (CuPy, multi-GPU; method details not in the abstract):
  - chr22 of 1000G 30x (~1.8M variants): <10 min on 8×2080 Ti vs >80 min PLINK.
  - PMBB chr1 (57,170 samples, ~1.38M variants): 49 min vs 22.7 h PLINK.
  - **Whole 1000G LD matrix (>10¹⁶ elements) in <6 h on 512 A100s** [pub, preprint].
    https://www.biorxiv.org/content/10.64898/2026.09.15.751759v1
- qLD/quickLD cast LD as GEMM: up to 95-97% of CPU/GPU peak, 49.5x over the state of the art [pub].
  https://research.utwente.nl/en/publications/qld-high-performance-computation-of-linkage-disequilibrium-on-cpu/ ,
  https://www.pubmed.gov/34062051/

**Estimate: phased 1000G** [est]
- 2,504 samples, K = 5,008 → 5,120 bits.
- chr22, 1.8e6 variants: 1.6e12 pairs × 5,120 = 8.3e15 bit-MACs ≈ 1.2 s compute.
- Whole genome, ~1.2e8 variants: 7.2e15 pairs × 5,120 = 3.7e19 ≈ 5,300 s ≈ **1.5 h on one H100**, versus
  "<6 h on 512 A100s".
- Output is the real problem: 7e15 r² values are many petabytes, so a fused r² threshold or sparse output
  epilogue is mandatory. That is exactly the engine's threshold-join strength.

**Kinship / GRM.**
- KING-robust style statistics are popcount-able: IBS0 and het-het counts. A GRM is a centred
  dosage-product matrix.
- GRMs are typically done in float or INT8. An INT8 tensor-core genotype-distance redesign exists for
  kernel ridge regression on 305K UK Biobank samples [pub]. https://arxiv.org/abs/2409.01712

**Epistasis (strong existing prior work, cite it).**
- Nobre, Ilic, Santander-Jiménez, Sousa (INESC-ID): "Exploring the Binary Precision Capabilities of Tensor
  Cores for Epistasis Detection" (2020) and "Retargeting Tensor Accelerators for Epistasis Detection"
  (IEEE TPDS 2021).
- "Tensor-Accelerated Fourth-Order Epistasis Detection on GPUs" (ICPP 2022): "835.4 tera quads/s" on an
  8×A100 HGX [pub, via search snippet]. https://dl.acm.org/doi/pdf/10.1145/3545008.3545066
- EPIClear (ICS'25, https://doi.org/10.1145/3721145.3725769). The text we opened says: "The fastest
  approaches are those relying on binary precision tensorized operations on modern GPUs", building
  contingency tables with AND+POPC (XOR+POPC on Turing, AND+POPC on Ampere) and reaching "up to 13 Peta SNP
  combinations per second" on 32 A100s [pub].
- So **binary tensor-core genotype counting is an established line**, all on mma.sync / pre-Hopper
  (wgmma not mentioned in the text we could extract).

**Prior 1-bit TC work for LD specifically.** None found. Searches tried: "GPU linkage disequilibrium
popcount", "tensor core LD r2", "genomic relationship matrix tensor cores int8 1-bit".

**Why it might not pay off.**
1. Most users need *windowed* LD (±1 Mb, ~10³ variant neighbours), which is a banded problem already fast
   on a CPU. Full long-range LD is a niche (ARCHER-LD argues it matters).
2. Unphased dosage with missingness gives only ~1.75x over INT8 tensor cores.
3. Biobank-scale N_samples (5e5) makes K huge, but N_variants is what drives the pair count.
4. Epistasis is already owned by the INESC-ID group.

**Verdict. Strong candidate outside LLM and robotics.** Phased all-pairs LD with a fused threshold is exact, compute-bound,
has public data, and has no 1-bit TC prior. One H100 versus a 512-A100 run is a striking comparison, though
it needs careful like-for-like scoping: same variant set, same output (thresholded vs full), and
phased vs unphased.

### 3.2 Genome sketch distances (Mash / sourmash / BinDash / Dashing)

**Mapping.** One-permutation MinHash with b = 1 bit per bucket gives K-bit sketches. Equal-bit count is
K − Hamming, and Jaccard comes from the b-bit estimator. b = 14 (BinDash's default) equality cannot be
done with AND+popc except through one-hot planes, at a 2^b cost.

**Accuracy estimate** [est]:
- ANI 95% with k = 21: Mash distance D = −(1/k)·ln(2J/(1+J)) = 0.05 → 2J/(1+J) = e^(−1.05) = 0.35 → J ≈ 0.21.
- The 1-bit match probability is p ≈ (1+J)/2 ≈ 0.606, so sd(Ĵ) ≈ 2·√(p(1−p)/K).
- K = 4,096 gives 0.015. Mash with s = 1,000 gives ≈ √(J(1−J)/s) ≈ 0.013.
- So **a 512-byte 1-bit sketch ≈ an 8,000-byte Mash sketch** for species-level screening. High-ANI
  resolution (>99.5%) needs much larger K; BinDash advises ≥ ~12,000 effective buckets [pub].
  https://github.com/jianshu93/bindash

**Today.**
- Mash RefSeq (~1.5e9 pairs): sketching 26.1 CPU-h, all pairs 6.9 CPU-h [pub].
  https://doi.org/10.1186/s13059-016-0997-x
- BinDash 2: ~1e11 pairs in ~1.8 h on a cluster, using b-bit (b = 14) one-permutation rolling MinHash with
  SIMD; all-vs-all on ~318K RefSeq prokaryotes [pub]. https://www.biorxiv.org/content/10.1101/2024.03.13.584875
- Dashing 2 (HLL/SetSketch). https://genome.cshlp.org/content/33/7/1218
- GTDB R220 has 596,859 genomes [pub]. https://gtdb.ecogenomic.org/stats/r220
- GTDB **never runs all-vs-all**: it uses skani for representatives × others (143,614 × 588,861 for R226)
  [pub]. https://forum.gtdb.ecogenomic.org/t/request-for-skani-output/808
- skani is >20x faster than FastANI for querying [pub]. https://pmc.ncbi.nlm.nih.gov/articles/PMC10630134

**Estimate** [est]
- All-vs-all on 6e5 genomes = 1.8e11 pairs at K = 4,096. Scaling the 1024-bit rate gives ≈ 1.25e12
  pairs/s, so ≈ **0.15 s on one H100**, versus hours for BinDash 2 on a cluster.
- At that point sketching dominates completely: ~2.4 TB of FASTA, assuming ~4 MB per genome.
- Mash's own split shows comparison grows from ~20% of total cost at 5e4 genomes to dominant at ≥ 5e5.

**Prior 1-bit TC work.** None found. Searches tried: "tensor core MinHash genome", "GPU Mash distance",
"k-mer sketch tensor core". HyperGen GPU-accelerates sketching only.

**Why it might not pay off.**
1. Practitioners avoid all-vs-all (GTDB, skani).
2. Sketching I/O dominates on the GPU side.
3. 1-bit sketches are not the community format: Mash and sourmash use 32/64-bit hashes, BinDash uses 14
   bits. Users would need to re-sketch.
4. The accuracy at high ANI is unproven.

**Verdict.** Excellent engineering fit and novel, but the "bottleneck" claim is weaker than it looks. Frame
it as "metagenome-assembled-genome (MAG) dereplication / clustering at 10⁶ scale", where all-vs-all is
actually run (dRep-style).

### 3.3 Cryptanalysis; 3.4 Chemistry fingerprints

Cryptanalysis is already covered in `docs/prior_work.md`: cryptanalysislib (WMMA bmma Hamming NN for
ISD/LPN-style steps), HQC (GF(2) polynomial multiplication on INT1 tensor cores), sseq (GF(2) GEMM). A
Hamming-threshold NN search is precisely the engine's threshold join. **Established use, low novelty: cite
only.** Chemistry is done in this project (`apps/allpairs`); nvMolKit uses `mma.sync` b1 Tanimoto (`docs/prior_work.md` B.1).

### 3.5 Iris codes (no face data)

**Deployed system (Worldcoin-style uniqueness, MPC)** [pub] (https://arxiv.org/abs/2405.04463): 12,800-bit
codes plus masks; masked fractional Hamming hd/ml with 31 rotations × 2 eyes; 4,194,304-code database; 3-party
MPC on 8 H100 per party at 4.29e9 comparisons/s. The paper writes the masked comparison as a {−1, 0, +1}
dot product, and the GPU dot products already run on **INT8 tensor cores via cuBLAS** (3 int8 GEMMs per
16-bit ring product), because the data is secret-shared in Z_{2^16}.

**Plaintext estimate** [est]: ternary × ternary = 4 AND-GEMMs; one batch of 1,984 rotated queries × 4.19e6
codes × 12,800 bits × 4 = 4.3e14 bit-MACs ≈ 60 ms on one H100.

**Why it does not matter.** At-scale deployments compute on secret shares, where operands are ring
elements, not bits (a boolean-shared variant would need interactive ANDs). Plaintext 1:N identification
runs ~1e6 comparisons/s per 3 GHz CPU core [pub] (https://www.cl.cam.ac.uk/~jgd1000/search.html), and
national systems are not compute-limited. **Verdict:** clean 4-GEMM mapping, no real customer; mention
only as an illustration of masked Hamming.

### 3.6 Error-correcting codes; 3.7 binary-code recommenders; 3.8 DNA-storage read clustering

- **ECC / nearest codeword.** Hard-decision ML decoding of a short code is argmin Hamming over the codebook
  (received words × codebook = fused top-1). Practical decoders (BP, OSD, SC-list) are algebraic or
  soft-decision (float), and codebooks are exponential in k. We found no GPU 1-bit TC ECC decoder but did
  not search deeply; the cryptographic variant (ISD) is §3.3. **Niche.**
- **Recommenders with binary hash codes.** Discrete CF / learning-to-hash score user codes vs item codes by
  Hamming, a direct fit. Production candidate generation uses ANN on float embeddings, and binary-code
  recommenders are mostly academic. **Citations not verified in this survey; low priority.**
- **DNA-storage clustering.** Rashtchian et al. (NeurIPS 2017) cluster ~5e9 reads "with 99% accuracy in 46
  minutes on 24 processors", 1000x faster than the prior state of the art, using an LSH-style hashing step
  before edit-distance checks [pub, via search summaries]
  (https://papers.nips.cc/paper_files/paper/2017/file/ab7314887865c4265e896c6e209d1cd6-Paper.pdf). A binary
  q-gram-signature Hamming filter would map to AND+popc, but we could not confirm their exact signature. Many
  tiny well-separated clusters favour hashing. **Niche.**

### 3.9 Graph triangle counting and common-neighbour counting

**Mapping (exact).** For adjacency bitmaps A, the common-neighbour count is (A·Aᵀ)_{uv} = popc(row_u ∧
row_v). The triangle count is Σ_{(u,v)∈E} popc(row_u ∧ row_v) / 3. Jaccard and Adamic-style link
prediction over all pairs uses the same GEMM.

**Today.** Sparse GPU kernels.
- TriCore: Twitter (1.2B edges) in 24 s on 1 GPU [pub]. https://www2.seas.gwu.edu/~howie/publications/TriCore-SC18.pdf
- TRUST: >1 trillion TEPS on >1,000 GPUs [pub]. https://cs.nju.edu.cn/tianchen/lunwen/2021/tpds21-zhibin.pdf
- Bisson & Fatica bitmap kernels.

**Prior 1-bit TC work (exists, must cite).**
- ToT, "Triangle Counting on Tensor Cores" (Chen & Yu, PPoPP'25 poster / TPDS): 11.56x end-to-end over the
  second-fastest method (3.81x in the TPDS version) [pub]. https://doi.org/10.1145/3710848.3710855 ,
  https://ieeexplore.ieee.org/abstract/document/11153046/
- **BTC-TC** (SC26 artifact): exact triangle counting with hybrid **bit tensor cores**
  (`m16n8k128.and.popc`, i.e. mma.sync) and CUDA cores on A100/H100/Blackwell. 1.92x kernel / 8.0x
  end-to-end geomean over ToT on 36 SuiteSparse graphs, exact on 36/36 vs ToT's 24/36 [pub, artifact
  README]. https://github.com/fanna1234/btc-tc-artifact , https://zenodo.org/records/21781806
- Also BLEST / BFS on tensor cores (https://arxiv.org/pdf/2606.05081) and TC-MIS
  (https://arxiv.org/html/2605.29604v1).

**Why it might not pay off.**
1. Real graphs are extremely sparse (average degree 10-100), so dense bitmaps are almost all zeros. Dense
   n³ work at n = 1e6 is 1e18 bit-MACs ≈ 40 h [est], versus seconds for sparse methods.
2. Tensor cores only help on dense tiles, which is what ToT and BTC-TC already exploit.
3. **The novelty is gone except for "wgmma vs mma.sync".**

**Verdict.** The literature **undermines** graph counting as a novel application. All-pairs common
neighbours / Jaccard on *dense-ish* graphs (k-mer de Bruijn neighbourhoods, meshes, small dense social
subgraphs) is still a fit, but it would be an incremental wgmma port of BTC-TC's idea.

---

## 4. Summary by area

**(a) LLM / AI.**
- **Binary late-interaction MaxSim: supported.** Vespa runs Hamming MaxSim in production with published
  nDCG and per-core throughput; no 1-bit tensor-core implementation found; genuinely M×N. Strong float
  GPU baselines exist (Flash-MaxSim, TileMaxSim), plus MUVERA/PLAID/EMVB. Caveats: 128→256 padding, a new
  segmented-max epilogue, memory-bound text shapes (≈4-6x over a CUDA-core kernel [est]).
- **Large-scale SimHash/MinHash dedup: partly undermined.** The incumbents (LSH banding: datatrove, NeMo
  Curator, SEDD, LSHBloom) do no N×M comparisons, and dense all-pairs on 1e9 docs is ~1 day per H100
  [est]. Keep only the "queries × corpus" audit framing (contamination vs many benchmarks, LSH-recall
  audit, exact join inside buckets/clusters).

**(b) Robotics.**
- **ORB brute-force relocalization / place recognition: moderately supported.** Exact fit (K = 256, no
  padding), no tensor-core prior, ~1 ms exact relocalization against 1e7 descriptors [est], and DBoW2 has
  documented low recall at 100% precision. Must be framed server-side (no H100 on robots; Orin lacks
  wgmma), and the field is moving to learned descriptors.
- **Batched voxel-bitmap collision checking: largely undermined for online planning.** VAMP/CAPT plan in
  tens of µs on one CPU core with ~10 ns checks; single-scene checks are GEMVs; sparse voxel→edge indexes
  (dynamic roadmaps) do ~10³x less work. Survives only as offline multi-scene × multi-edge or
  robot × robot exclusion tables, benchmarked against VAMP, cuRobo and a sparse inverse-index GPU kernel.

**(c) Genomics and other areas.**
- **Phased LD r² all-pairs: supported, probably the strongest candidate in this group.** Exact, one GEMM per pair, no 1-bit TC
  LD prior found, a 512-A100 published comparison point (ARCHER-LD), public 1000G data. Cite the
  binary-TC epistasis line (Nobre et al.) as related work.
- **Graph common-neighbour counting: undermined on novelty.** ToT and BTC-TC (bit tensor cores,
  mma.sync) already exist.

---

## 5. Ranked shortlist

Scores are 1 (bad) to 5 (good).
- **Fit**: how directly it maps to dense AND+popc GEMM. E = exact answer; A = exact on an
  approximate/binarized representation.
- **Bottleneck**: is today's bottleneck really the N×M comparison?
- **Data**: availability of public data for a quick prototype.
- **Novel**: no prior 1-bit tensor-core work found.

Licenses marked "(verify)" are from memory and were not checked in this survey.

| # | Application | Fit | Bottleneck | Data | Novel |
|---|---|---|---|---|---|
| 1 | Binary late-interaction (ColBERT/ColPali) exhaustive Hamming-MaxSim | 4 (A) | 4 | 5 | 5 |
| 2 | Phased LD r² all-pairs with fused threshold | 5 (E) | 4 | 5 | 4 |
| 3 | 1-bit MinHash all-vs-all genome distance / MAG dereplication at 10⁵-10⁶ | 5 (A) | 3 | 4 | 5 |
| 4 | Contamination / near-dup audit: eval sets × web corpus (1-bit MinHash or SimHash) | 4 (A) | 3 | 5 | 4 |
| 5 | ORB/BRIEF exact brute-force relocalization / loop closure vs a large map (server-side) | 5 (E) | 3 | 4 | 5 |
| 6 | Multi-scene / multi-robot swept-volume voxel exclusion tables | 4 (E) | 2 | 3 | 4 |
| 7 | All-pairs common neighbours / triangle counting | 5 (E) | 4 | 5 | 1 |
| 8 | Binary/ternary NN layers (BitNet-style) | 3 (E) | 2 | 4 | 1 |

Proposed prototype, serious baseline and data for each (licenses marked "(verify)" are from memory):

| # | Prototype | Baselines | Data |
|---|---|---|---|
| 1 | Binarize ColBERTv2/answerai-colbert tokens (BEIR subsets, MS MARCO passages) or ColPali patches (ViDoRe); exhaustive Hamming-MaxSim on one H100 with segmented-max epilogue, float rerank of top 100; QPS vs nDCG@10 | PLAID (`colbert-ai`, MIT), MUVERA, Flash-MaxSim FP16/INT8 on the same H100, CUDA-core popcount MaxSim, Vespa's published 2e8 Hamming/s/core | BEIR (per-dataset licenses; MS MARCO non-commercial research terms (verify)), ViDoRe (verify) |
| 2 | All-pairs r² ≥ 0.2 on 1000 Genomes 30x phased chr22 (~1.8M variants × 5,008 haplotypes) | PLINK 2 `--r2-phased`, ARCHER-LD (chr22 <10 min on 8×2080 Ti), quickLD | IGSR open data reuse (verify) |
| 3 | 4,096-bit one-permutation 1-bit MinHash for GTDB R220 representatives (113K) or all 597K genomes; threshold join at ANI ≥ 95% equivalent; validate vs skani | BinDash 2, Mash, Dashing 2, skani | GTDB CC BY-SA 4.0 (verify); NCBI RefSeq public |
| 4 | 1024-bit 1-bit MinHash (5-gram shingles) of FineWeb sample-10BT/100BT vs MMLU/GSM8K/HumanEval items; exact threshold join; measure LSH false negatives of datatrove's 14×8 banding | datatrove MinHash LSH, NeMo Curator fuzzy dedup, FAISS `GpuIndexBinaryFlat` | FineWeb ODC-By 1.0 (verify) |
| 5 | 256-bit ORB on TUM RGB-D / KITTI odometry; exact top-2 + ratio test of every frame vs all keyframes; recall@100% precision and latency vs DBoW2 | DBoW2 / ORB-SLAM3 vocabulary, OpenCV `cuda::DescriptorMatcher` (BF Hamming), FAISS GPU binary flat | TUM RGB-D CC BY 4.0 (verify); KITTI CC BY-NC-SA 3.0 (verify) |
| 6 | Panda PRM edges (1e4) × 10³ MotionBenchMaker scenes voxelized at 2 cm; full collision table in one GEMM | VAMP (Apache-2.0), cuRobo (Apache-2.0), sparse voxel→edge inverse-index GPU kernel | MotionBenchMaker (verify) |
| 7 | wgmma port on dense tiles of SuiteSparse/SNAP graphs | BTC-TC, ToT, TRUST | SuiteSparse (public) |
| 8 | None recommended (INT8 tensor cores win at ≥ 8 bit-plane products) | ABQ-LLM, Microsoft BitNet W2A8 kernel, cuBLASLt INT8 | — |

**Recommendation (as of this survey).**
- Prototype #1 (LLM) and #5 (robotics) first.
- #2 is the strongest candidate outside LLM and robotics.
- #3 would be the most surprising result.
- Drop online collision checking (#6 only in its table framing) and graph counting (#7, novelty already
  taken).

Prototypes of #1, #4 and #5, and of #8 despite the negative verdict, were subsequently built and measured; see
`docs/applications.md`.
