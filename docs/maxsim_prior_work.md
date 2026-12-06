# Prior work: binary and exhaustive late-interaction (ColBERT, ColPali) retrieval

Compiled 2026-12-06 from web research only. This extends [`applications_survey.md`](applications_survey.md) §1.2, which
already covers the Vespa ColPali blog, the Vespa ColBERT embedder, Flash-MaxSim, TileMaxSim and short
notes on MUVERA and EMVB. General 1-bit tensor-core similarity search (nvMolKit, cryptanalysislib,
wgmma b1 GEMMs, FAISS binary) is in [`prior_work.md`](prior_work.md). Neither is repeated here beyond one line.

**Every number below is published by the cited source, not measured in this repository**, unless it is marked
*[derived]* (simple arithmetic on published numbers). "Opened" means the page or the PDF text was read.
"Snippet" means only a search-result summary was seen.

**The approach of `apps/maxsim`, for comparison.** 128-bit sign codes per token. Exhaustive (no index) scoring
Σ_i max_j (128 − Hamming(q_i, d_j)) of every document on an H100 with Hopper
`wgmma ... .b1.b1.and.popc` (BGMMA), then a float MaxSim rerank of the top-k′.

## 0. The closest prior work is colsearch (formerly voyager-index), an open-source project

**ddickmann/colsearch** (https://github.com/ddickmann/colsearch). Files opened: `CHANGELOG.md`, `README.md`,
`benchmarks/competitive_benchmark.md`, `benchmarks/_smoke_b1_mma.py` and
`colsearch/_internal/kernels/cuda_b1_rroq158/{__init__.py,_kernel.cu}`. The repo was created
2026-03-31, the b1 kernel ships in release 0.1.7, and the benchmark file is dated 2026-04-21.
- **What it is:** an open-source ColBERT/ColPali engine with a **fused CUDA MaxSim kernel on H100
  binary tensor cores**, `mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc`, with the running
  max kept in registers. It calls this the "production fast-lane for the rroq158 whole-corpus and
  large-candidate MaxSim path on Hopper (H100, GH200) and Blackwell". It is on by default for sm ≥ 90.
- **Codec:** "RROQ-1.58" is ternary per doc token: a sign plane plus a nonzero plane, with a group
  scale and a RaBitQ-style FWHT rotation, about 40 B/token. Queries use 4 bit-planes. The score is a
  weighted AND-popcount inner-product estimate, not Hamming similarity.
- **Published H100 numbers:** smoke test (2048 docs × 288 tokens, 32 query tokens): Triton popc
  0.491 ms/query vs fused b1 MMA 0.203 ms/query (2.41×). BEIR-8 GPU geomean: rroq158 294.4 QPS, fp16
  446.7 QPS, FastPlaid 143.2 QPS (copied from FastPlaid's README); largest corpus quora, 522,931 docs.
  rroq158 is "within ≤ 4 NDCG@10 points" of fp16 (GTE-ModernColBERT-v1). The GPU run uses a
  "full-corpus fast path that bypasses LEMUR routing"; CPU routes (LEMUR + FAISS) above 100k docs.
  Caveat: the b1 kernel is specialised to dim 128 and S = 32; other shapes fall back to a Triton popc
  kernel. Which kernel served each BEIR row was not verified.
- **Same as here:** binary tensor-core AND+popc MaxSim, exhaustive whole-corpus scoring on H100, a
  fused max epilogue. **Different:** warp-level `mma.sync` (BMMA), not `wgmma` (BGMMA); ternary docs ×
  4-bit queries, not 1-bit × 1-bit Hamming; corpora ≤ 0.52M docs, with no MS MARCO; no paper.

**Consequence:** binary tensor-core MaxSim and exhaustive GPU binary late interaction both predate this
repository.

## 1. Binary / Hamming MaxSim in production systems

**Vespa (CPU).** The survey already has 2e8 Hamming/s/core and DocVQA 52.4/49.5/51.6. New here:
- *Issue #32232* (https://github.com/vespa-engine/vespa/issues/32232, 2024-08-23 to 09-23): int8
  MaxSim with 1/(1+Hamming over 128 bits), shipped in Vespa 8.404.8 ("improved hamming based max sim
  by 30x"). DocVQA nDCG@5 (500 docs reranked): float 54.4, inverted-Hamming 49.8.
- *ColPali blog* (https://blog.vespa.ai/scaling-colpali-to-billions/, 2024-09-20):
  `sum(reduce(1/(1+sum(hamming(q,p),v)), max, p), q)`. 1,000 pages × 1,030 patches × 20 query vectors
  take ~100 ms on one core (~200M Hamming/s/core, ~3.5× faster than float).
- *pyvespa ColBERT* (https://vespa-engine.github.io/pyvespa/examples/colbert_standalone_Vespa-cloud.html):
  `tensor<int8>(token{}, v[16])`, 32 OR-ed HNSW-Hamming `nearestNeighbor` operators (targetHits 100),
  then *asymmetric* MaxSim (float query · `unpack_bits`). No numbers. Binarizing doc
  (https://docs.vespa.ai/en/rag/binarizing-vectors.html): `binarize | pack_bits`. No numbers.
- *Mantere* (https://oskrim.github.io/engineering/2026/08/13/chunked-hamming-maxsim.html, 2026-08-13):
  chunked Hamming MaxSim (32 q × 301 chunks × 138 vectors) goes from 91.8 ms to 2.8 ms (14.5M to 475M
  comparisons/s). **Hardware is not stated.**
- No per-node figure was found. Same/different: binary Hamming MaxSim as here, but **CPU** and
  **HNSW-pruned**.

**Qdrant.** `MAX_SIM` multivectors, 1/1.5/2-bit BQ with `rescore`/`oversampling`. The course page
(https://qdrant.tech/course/multi-vector-search/module-3/quantization-techniques/) calls binary
speed-ups "theoretical" (~20–40×) and gives no binary quality. GPU support is for HNSW build only:
"queries always run on CPU" (https://qdrant.tech/gpu-indexing/, snippet). A snippet cites "76.4% quality
at 1-bit without rescoring" from a Qdrant blog (URL not verified).

**Weaviate.** Multi-vector GA in v1.30, MUVERA in v1.31. HNSW multi-vectors take PQ/BQ/RQ/SQ, and
HFresh (v1.40+) always uses 1-bit RQ on MUVERA. MUVERA gives "~70%" less memory on LoTTE
(https://docs.weaviate.io/weaviate/configuration/compression/multi-vectors, https://weaviate.io/blog/muvera,
snippets). CPU ANN.

**Milvus/Zilliz.** https://docs.zilliz.com/docs/index-struct-array (opened) lists `BINARY_VECTOR |
AUTOINDEX | MAX_SIM_HAMMING, MAX_SIM_JACCARD`. **Hamming MaxSim is a shipped metric.** No performance
numbers were found.

**LanceDB.** Cosine MaxSim multivectors only. No binary multivector support was found
(https://docs.lancedb.com/search/multivector-search, snippet).

**Elastic.** Bit-vector Hamming first pass plus ColPali rerank
(https://www.elastic.co/search-labs/blog/scale-late-interaction-model-colpali, snippet).

## 2. ColBERT compression / efficient late-interaction literature

**ColBERTv2** (Santhanam et al., https://arxiv.org/abs/2112.01488; NAACL 2022; PDF text opened)
- **Encoding:** a 4 B centroid id plus a 1- or 2-bit residual per dim, giving 20 or 36 B/vector versus
  256 B fp16.
- **MS MARCO index:** 154 GiB for ColBERT, versus 16 GiB (1-bit) or 25 GiB (2-bit) for ColBERTv2,
  including a 4.5 GiB inverted list (§5.3).
- **App. B:** vanilla ColBERT scores 36.2 MRR@10 / 82.1 R@50 uncompressed, 36.2/82.3 with 2-bit
  residuals and 35.5/81.6 with 1-bit residuals.
- **Footnote 7:** an earlier **BPR-style binary ColBERT without centroids** scored **34.8 / 35.7
  MRR@10 and 80.5 / 81.8 R@50 (1-bit / 2-bit)**, with FAISS candidate generation.
- **Latency:** "50–250 ms per query" on Titan V GPUs (App. C, F).
- **Same/different:** residual-compressed and centroid-pruned. Footnote 7 is the closest published
  quality point to the sign codes used here.

**PLAID** (Santhanam, Khattab, Potts, Zaharia, https://arxiv.org/abs/2205.09707; CIKM 2022; the
May 2022 preprint PDF was read)
- **Method:** centroid interaction and pruning (t_cs) plus a CUDA residual-decompression kernel.
- **Data:** MS MARCO v1 has 8.8M passages and **597.9M tokens**. The index is 24.6 GiB vanilla and
  21.6 GiB for PLAID (Table 1). Everything is 2-bit.
- **Table 2 settings:**
  - k = 10: nprobe 1, t_cs 0.5, ndocs 256;
  - k = 100: 2, 0.45, 1024;
  - k = 1000: 4, 0.4, 4096.
- **Hardware:** Xeon Gold 6132 (28 cores / 56 threads) and **TITAN V** (12 GB).
- **Latency method:** mean over 6,980 dev queries, min of 3 trials, query encoding excluded.
- Table 3 (MS MARCO v1 dev):

  | System | MRR@10 | R@100 | R@1k | 1-CPU ms | 8-CPU ms | GPU ms |
  |---|---|---|---|---|---|---|
  | Vanilla ColBERTv2 (p=2, c=2^13) | 39.7 | 90.4 | 96.6 | 3485.1 | 921.8 | 53.4 |
  | Vanilla ColBERTv2 (p=4, c=2^16) | 39.7 | 91.4 | 98.3 | – | 4568.5 | 259.6 |
  | PLAID (k=10) | 39.4 | – | – | 185.5 | 31.5 | 11.5 |
  | PLAID (k=100) | 39.8 | 90.6 | – | 222.3 | 52.9 | 20.2 |
  | PLAID (k=1000) | 39.8 | 91.3 | 97.5 | 352.3 | 101.3 | 38.4 |

- **Same/different:** GPU, but Volta, a pruned candidate set and 2-bit residuals, with no bit-level
  tensor-core ops.

**EMVB** (Nardini, Rulli, Venturini, https://arxiv.org/abs/2404.02805; ECIR 2024; HTML opened)
- **Method:** per-query-term **bit vectors** of close centroids (XOR/popcount) as a prefilter before
  centroid interaction, plus AVX-512 and PQ (m = 16/32).
- **Hardware:** single thread on a Xeon Gold 5318Y.
- **Table 1** (MS MARCO, ms / MRR@10 / R@100 / R@1k):
  - k = 10: PLAID 131 / 39.4 vs EMVB 62 / 39.4.
  - k = 1000: PLAID 260 / 39.8 / 91.3 / 97.5 vs EMVB 93 / 39.5 / 91.4 / 97.5.
- **Same/different:** bit ops on *centroid* membership, not token Hamming MaxSim. CPU, pruned.

**Bi-ColBERT** (Chen, Zhang, Guo, Tang, King, https://aclanthology.org/2022.aacl-short.14; AACL-IJCNLP
2022; PDF text opened)
- **Method:** post-training binarization of ColBERT tokens.
- **Eq. 9:** MaxSim = Σ_i max_j ω_qi ω_dj · count(xnor(·)), an explicit bit-wise MaxSim. The paper
  says: "We plan to develop hardware-adapted computation operators (e.g., 'bit-wise tensors') in
  future."
- **Table 1** (top-1000 *rerank*, MS MARCO): 31.7 MRR@10, versus 32.8 for its ColBERT start point and
  34.9 for official ColBERT.
- **Efficiency:** 15.1× smaller and 7.3× faster scoring (NumPy, CPU).
- **Same/different:** same idea, but rerank-only on CPU. No paper named "BitColBERT" was found.

**ColBERTer** (Hofstätter et al., https://arxiv.org/abs/2203.13088, 2022, snippet): whole-word
pooling and 32/16/8/1 dims, storage "up to 2.5×" smaller. Not sign codes.
**XTR** (Lee et al., https://arxiv.org/abs/2304.01982, NeurIPS 2023): scoring is "two-to-three orders
of magnitude cheaper than that of ColBERT", BEIR +2.8 nDCG@10. Pruned (ScaNN).
**WARP** (Scheerer, Zaharia, Potts, Alonso, Khattab, https://arxiv.org/abs/2501.17788, SIGIR 2025):
XTR with 2/4-bit residuals. **CPU only** (single thread, Xeon Gold 6132); GPU and "exhaustive
approaches" are future work. LoTTE Pooled: 171.3 ms vs 2156.3 ms for XTR/ScaNN (Table 2), and 95 ms vs
405 ms for PLAID (text). The abstract says "41×"/"3×", the conclusion "33×".

**MUVERA** (Dhulipala et al., https://arxiv.org/abs/2405.19504; arXiv lists no venue): FDEs, then
DiskANN, then MaxSim rerank. PQ-256-8 gives 32× compression and "up to 20×" QPS, on Sapphire Rapids
c3-standard-176. "10% improved recall with 90% lower latency" vs PLAID on BEIR on average, but "did not
outperform PLAID" on MS MARCO.

**CITADEL** (Li et al., https://arxiv.org/abs/2211.10411, ACL 2023, PDF text opened)
- Token routing. Table 1 (MS MARCO dev, MRR@10 with **A100** GPU / CPU ms per query):

  | Model | MRR@10 | GPU ms | CPU ms |
  |---|---|---|---|
  | CITADEL+ | 0.399 | 3.21 | 635 |
  | ColBERT-v2 | 0.397 | 122 | 3275 |
  | ColBERT-PLAID | 0.397 | 55.0 | 370 |

- Pruned, float.

**DESSERT** (Engels et al., https://arxiv.org/abs/2210.15748, NeurIPS 2023): LSH, 4 cores of a Xeon
E5-2680 v3. Table 2 (MS MARCO): 9.5 ms / 35.7 MRR@10 and 15.5 ms / 37.2 vs PLAID 45.1 ms / 39.2.
R@1000: 22.7 ms / 95.1 vs PLAID 100 ms / 97.5.
**HPC-ColPali** (Bach 2025, https://arxiv.org/abs/2506.21601, snippet): Hamming over k-means
*centroid-id bits* (not sign codes), with HNSW. "30–50% lower query latency".

**Exhaustive MaxSim kernels and libraries (float / int8 / fp8, no binary)**
- *Flash-MaxSim* (Pony et al., IBM; arXiv 2605.29517; EMNLP 2026 Industry,
  https://aclanthology.org/2026.emnlp-industry.51/): A100, FP16 and INT8. Peak inference memory is
  1.4–2.6× lower than chunked, and nDCG@10 is within 5e-4 of FP32. Throughput is in the survey.
- *TileMaxSim* (arXiv 2606.26439): H100, FP16 tensor cores vs PQ. The PQ-fused kernel moves 15.9×
  fewer bytes but is 3.0× slower than exact FP16.
- *late-interaction-kernels* (https://github.com/hcompai/late-interaction-kernels, docs/benchmarks.md
  opened): H100 SXM, bf16 Triton.
  - Nq 1, Nd 1k, Lq 32, Ld 1024: 0.096 ms vs 0.793 ms eager.
  - "8–23×" faster than fast-plaid on full-corpus scoring.
  - fp8 is 0.90–1.29× its own bf16.
- *erikkaum/maxsim* (https://github.com/ErikKaum/maxsim, snippet): exact CUDA/Metal.
- *mixedbread maxsim-cpu* (https://www.mixedbread.com/blog/maxsim-cpu, 2025): Rust SIMD fp32.
  - 1000-doc rerank: 3.36 ms vs 50.3 ms for NumPy (hardware unstated).
  - ~9–10× PyTorch on a 32-core EPYC 9354.
- *LightOn FastPlaid* (https://blog.lighton.ai/blog-posts/fastplaid-bringing-multi-vector-search-to-production-scale):
  a Rust GPU PLAID-style index, "+554% QPS" vs Stanford PLAID. Setup not given.
- *NumKong* (https://github.com/ashvardanian/NumKong): CPU MaxSim with an int8 screen and float refine.
- *Whole-corpus exact float MaxSim:* a ConstBERT/ColBERTv2 reproduction scored all 6.4M docs for 100
  queries (https://scholarsmine.mst.edu/cgi/viewcontent.cgi?article=3202&context=comsci_facwork,
  snippet).
- *LinkedIn* (arXiv 2608.28968): an FP8 GPU coarse ranker that "scores the full corpus", then an FP16
  rerank, at ">500 QPS per shard replica". This is a multi-slot max, not ColBERT, and no GPU model is
  named.

## 3. GPU tensor cores for Hamming search in general (beyond `prior_work.md`)

- **Already in prior_work.md:** nvMolKit, cryptanalysislib, booltn/sseq and FAISS. Re-checked here:
  FAISS `faiss/gpu/impl/BinaryDistance.cu` (main) uses CUDA-core `__popc(q ^ v)` with fused k-select,
  no mma.
- **cuVS:** a binary quantizer, CAGRA `bitwise_hamming`, IVF-Binary and `DistanceType::BitwiseHamming`
  (https://docs.nvidia.com/cuvs/api-reference/cpp-api-neighbors-ivf-binary, snippet). No
  brute-force Hamming path and no tensor-core path was found.
- **Jian et al.** (arXiv 2008.02002, 2020): GPU exhaustive XOR top-k on 3–4-bit codes. No tensor cores
  or numbers in the abstract.
- **Conclusion:** colsearch is the only binary-tensor-core late-interaction user found. No
  retrieval/ANN use of **wgmma b1** was found.

## 4. Official ColBERTv2 quality on MS MARCO passage dev.small (6,980 queries)

| Source | Setting | MRR@10 | R@50 | R@100 | R@1k |
|---|---|---|---|---|---|
| ColBERTv2 paper, Table 4 ("Official Dev (7k)") | b = 2, end-to-end | **39.7** | **86.8** | – | **98.4** |
| ColBERTv2 paper, Table 4 ("Local Eval (5k)", not dev.small) | b = 2 | 40.8 | 86.3 | – | 98.3 |
| PLAID Table 3, vanilla ColBERTv2 p=4, c=2^16 | 2-bit | 39.7 | – | 91.4 | 98.3 |
| PLAID Table 3, vanilla ColBERTv2 p=2, c=2^13 | 2-bit | 39.7 | – | 90.4 | 96.6 |
| PLAID Table 3, PLAID k=1000 | 2-bit | 39.8 | – | 91.3 | 97.5 |
| ColBERTv2 App. B fn. 7, binary ColBERT (v1 model) | 1-bit / 2-bit sign | 34.8 / 35.7 | 80.5 / 81.8 | – | – |

**Settings.**
- **Checkpoint:** the `artifact.metadata` of `colbert-ir/colbertv2.0`
  (https://huggingface.co/colbert-ir/colbertv2.0, opened) sets `doc_maxlen: 180`, `query_maxlen: 32`,
  `dim: 128`, `similarity: cosine`.
- **Paper:** "Unless otherwise stated, we compress ColBERTv2 embeddings to b = 2 bits per dimension",
  with probe = 4 on MS MARCO (App. F). The README indexes MS MARCO with `nbits=2`.
- **Repo defaults differ:** `ColBERTConfig` defaults are `doc_maxlen=220` and `nbits=1`
  (`colbert/infra/config/settings.py`), so set 180 and 2 explicitly.
- **Corpus size:** MS MARCO v1 has 597.9M tokens (PLAID Table 1). *[derived]* At 16 B/token that is
  ≈ 9.6 GB.

## What is not new, and what differs here

**Not new.**
- Binary/Hamming MaxSim: Vespa (CPU, 2024), Milvus `MAX_SIM_HAMMING`, Bi-ColBERT (2022, xnor-popcount MaxSim, with
  "bit-wise tensors" named as future work) and ColBERTv2 footnote 7.
- A binary first stage plus float rerank: Vespa (DocVQA 49.5 → 51.6) and Elastic.
- Exhaustive GPU MaxSim: Flash-MaxSim, late-interaction-kernels and TileMaxSim (float/int8/fp8).
- Binary tensor-core MaxSim on H100: colsearch shipped open source in April 2026
  (`mma.sync ... b1.b1.s32.and.popc`, whole-corpus, BEIR QPS).
- 1-bit tensor-core similarity search in general (nvMolKit, cryptanalysislib).

**What differs in `apps/maxsim`**, to our knowledge and within the search scope below:
- (a) Late-interaction scoring on the Hopper **warpgroup `wgmma ... .b1.b1.and.popc` (BGMMA)** path. The prior
  binary-tensor-core MaxSim found uses warp-level `mma.sync`.
- (b) **Symmetric 1-bit × 1-bit Hamming MaxSim** on binary tensor cores. colsearch is ternary × 4-bit.
- (c) Exhaustive index-free scoring of a full **MS MARCO-scale corpus (8.8M passages, ~0.6B tokens)** on one H100.
  No published QPS for exhaustive MaxSim at that scale was found. PLAID, EMVB, WARP, MUVERA, DESSERT and CITADEL all
  prune.
- (d) MS MARCO dev.small MRR@10 / R@k for exhaustive 1-bit scoring plus float rerank, set against the official numbers
  above, and a PLAID run on the same machine.

PLAID's published 11.5–38.4 ms were measured on a TITAN V (2022); they are not comparable with H100 numbers.

## Search queries run (scope of the search)

Web searches (standard unless marked "ext."), separated by " | ":
Vespa ColBERT binarized hamming MaxSim unpack_bits int8 tensor | Qdrant multivector binary quantization
ColBERT MaxSim | Weaviate multi-vector MUVERA ColBERT binary quantization | Milvus multi-vector ColBERT
MAX_SIM binary LanceDB multivector hamming | Milvus EmbeddingList MAX_SIM_HAMMING binary vector struct
array | binary token representations ColBERT late interaction 1-bit hashing paper | "BitColBERT" OR
"binary ColBERT" late interaction hamming | ColBERTer bag of whole-words reduced dimension 1 byte per
vector Hofstätter 2022 | CITADEL conditional token interaction dynamic lexical routing latency GPU CPU
PLAID 2022 | DESSERT efficient multi-vector retrieval LSH vector set search 2022 Engels | FastPLAID
LightOn GPU Rust CUDA PLAID speedup benchmark | mixedbread maxsim-cpu library late interaction SIMD
benchmark | exhaustive MaxSim GPU kernel brute force late interaction Triton CUDA library | binary tensor
core Hamming distance nearest neighbor search GPU bmma popcount retrieval | FAISS GpuIndexBinaryFlat
hamming GPU implementation popcount tensor core | cuVS binary quantization bitwise hamming brute force IVF
CAGRA support | cuVS brute force BitwiseHamming metric supported distance types | XNOR popcount tensor
core similarity search hashing binary codes GPU "tensor cores" retrieval paper | "tensor core" "Hamming"
top-k search binary codes GPU 1-bit MMA nearest neighbor 2024 2025 (ext.) | "late interaction" binary
tensor cores OR "1-bit tensor core" OR "bit tensor core" MaxSim (ext.) | Qdrant GPU indexing multivector
binary quantization hamming MaxSim comparator documentation | Jina ColBERT v2 binary embeddings hamming
late interaction compression | HPC-ColPali binary quantization hamming late interaction patch embeddings
| exhaustive brute-force ColBERT search full corpus GPU MS MARCO without index late interaction (ext.) |
binary multi-vector retrieval hamming MaxSim GPU 2025 2026 arXiv token binarization ColBERT (ext.)

GitHub code search (`gh search code`): `"b1.b1" "popc" maxsim` (found colsearch), `"b1.b1" maxsim`,
`"and.popc" maxsim`, `"and.popc" colbert`, `"xor.popc" colbert`, `"b1.b1" hamming topk`,
`wgmma b1 hamming`, `"bmma" colbert`, `hamming maxsim cuda`, `"maxsim" "__popc"`. The last query,
`"hamming" "late interaction" cuda`, hit the API rate limit and did not run. Repo searches:
`hamming maxsim`, `binary colbert gpu`.

PDFs whose text was extracted and read: ColBERTv2, PLAID, Bi-ColBERT, CITADEL, DESSERT. The ColBERTer
PDF was downloaded but only searched by snippet. Not fetched or not verified: the Qdrant 76.4% blog URL,
the ConstBERT reproduction PDF, the full ColBERTer and HPC-ColPali texts, the pylate-rs and Jina docs,
and the FastPlaid README benchmark table (only the LightOn blog was opened).
