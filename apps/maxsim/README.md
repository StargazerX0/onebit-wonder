# apps/maxsim: exhaustive binary ColBERT late interaction (MaxSim), prototype

`maxsim` scores **every** document of a collection against every query with ColBERT-style late interaction, where each
128-d token embedding is reduced to 128 sign bits, and returns the exact top-k per query. There is no index and no
candidate generation: every (query token, document token) pair is evaluated on the H100 1-bit tensor core. On a
2,007,011-passage MS MARCO subset with ColBERTv2 embeddings it runs at 1,669-1,694 queries/s on one H100 (batch of all
6,980 dev queries), against 177 queries/s for a fused FP16 Triton MaxSim kernel on the same GPU. Binary scores alone lose
some quality (MRR@10 0.6318 vs 0.6584 for float); re-ranking the binary top-100 with the float embeddings recovers the
float result (0.6584).

This is a prototype: all numbers are for the 2M-passage subset; full-collection results are not available yet (see
the section "Full-collection results (8.8M passages)" below).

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

## Build

From the repository root, `make` puts the binaries in `$BUILD` (default `build/`). This app uses the binary
`maxsim` (source `apps/maxsim/maxsim.cu`). The Python side (data preparation, ColBERTv2 encoder, float/binary baselines,
Triton kernel, checks) needs torch 2.5.1 + transformers 4.46.3; see [DATA.md](DATA.md).

| file | purpose |
|---|---|
| `maxsim.cu` | the 1-bit tensor-core MaxSim with exact top-k; built-in synthetic mode and CPU check |
| `colbert_enc.py` | ColBERTv2 encoder with plain transformers (replicates colbert-ai preprocessing) + `pack_codes` |
| `prepare_data.py` | raw MS MARCO / BEIR -> common TSV layout (subset rule) |
| `encode_corpus.py`, `run_encode_msmarco.sh` | sharded multi-GPU encoding, merge, queries |
| `maxsim_lib.py` | length-bucketed GPU layout, exhaustive float / binary MaxSim, exact top-k, float re-rank, metrics (trec_eval conventions: linear-gain nDCG, rel > 0 relevant, recall = \|rel and top-k\| / \|rel\|) |
| `maxsim_triton.py` | fused FP16 tensor-core MaxSim Triton kernel (baseline) |
| `baselines.py` | float / binary / re-rank runs -> `results/maxsim_baselines.csv` |
| `verify.py` | independent numpy checks of the encoded files and of the reference top-1000 |

## Quick run on synthetic data (no download)

Passing `synth` as the document and query file makes `maxsim` generate random documents with random lengths (1-128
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

## Options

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

## Real data

- Model: ColBERTv2 checkpoint `colbert-ir/colbertv2.0` (MIT license per the model card).
- Corpus: MS MARCO passage ranking. **MS MARCO is licensed for non-commercial research purposes only**; do not
  redistribute derived embeddings outside that use. Sanity sets: BEIR SciFact (CC BY 4.0 / ODC-By 1.0) and FiQA-2018
  (no license stated; treat as research-only).
- `msmarco_2m` subset: passages with pid 0..1,999,999 plus the 7,011 dev.small-relevant passages with pid >= 2,000,000
  = **2,007,011 documents**, 132,215,329 tokens (mean 65.9 per document). All 6,980 dev.small queries are used.
- `doc_maxlen = 128` tokens (ColBERTv2 uses 180 for MS MARCO and 300 for BEIR), because the kernel stores one document
  per 128-token tile. On SciFact this costs about 0.09 nDCG@10 and on FiQA about 0.04 (float MaxSim at doc_maxlen 128 vs
  300, `results/maxsim_baselines.csv`); MS MARCO passages are short, so few are truncated.

Downloads, encoder details, file formats and the exact encoding commands are in **[DATA.md](DATA.md)**. The codes for
the subset take 8.2 GB on disk (and on the GPU); the fp16 token embeddings (for the float baselines and the re-rank)
34 GB.

### Commands for the measured runs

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

## Measured results (2M-passage subset)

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

**Published, not measured here** (full 8.8M collection, different GPU; `results/maxsim_baselines.csv` carries them as
published rows): PLAID ColBERTv2 k=1000, MRR@10 0.398, R@100 0.913, R@1000 0.975, 38.4 ms/query on a TITAN V; vanilla
ColBERTv2 MRR@10 0.397, 53.4 ms/query (arXiv:2205.09707, Table 3). These are **not comparable** with the subset rows:
different collection size, hardware and query mode (one query at a time).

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

## Full-collection results (8.8M passages)

**Not yet available.** The full MS MARCO collection (8,841,823 passages) has not been measured with this app; the
numbers will be added here. Table skeleton:

| method | QPS (1 H100) | MRR@10 | Recall@100 | Recall@1000 | latency | GPU memory |
|---|---|---|---|---|---|---|
| binary MaxSim, 1-bit tensor core (`maxsim`) | | | | | | |
| binary top-100 -> float re-rank | | | | | | |
| float exhaustive MaxSim, Triton fused | | | | | | |
| PLAID, same machine | | | | | | |

**Estimate (not measured):** scaling the subset throughput linearly with the number of documents gives about
**380 QPS** and about **36 GB** of GPU memory for the binary codes of the full collection. This is a linear
extrapolation only, not a measurement.

## Limitations

- **Subset only.** All measured numbers are for the 2,007,011-passage subset, which contains every relevant passage of
  dev.small but only 22.6 % of the distractors. Absolute MRR@10 (0.66) is therefore much higher than full-collection
  values in the literature (0.397 for ColBERTv2); **only relative comparisons between methods on the same subset are
  meaningful**.
- **doc_maxlen 128** instead of ColBERTv2's 180 (MS MARCO) / 300 (BEIR); longer documents need several tiles and a
  cross-tile max, which is not implemented.
- **1,690 QPS is batch throughput** (all 6,980 queries, or batches of 64). With 2 queries per batch it drops to 740 QPS.
- **No same-machine PLAID baseline.** An attempt with the official colbert-ai 0.2.22 (nbits=2, doc_maxlen=128, 1 GPU)
  did not finish: with only faiss-cpu installed, the k-means for 131,072 centroids over about 132 million token vectors
  ran on the CPU, and the index build was stopped after 68 minutes (about 8 CPU-hours) before the encoding and
  compression steps had started. No PLAID numbers were obtained; only the published numbers above are given, and they
  are not directly comparable. The PLAID script is not part of this directory.
- **Binary alone loses quality** (MRR@10 0.6318 vs 0.6584 float); matching float quality needs a float re-rank of the
  top-100, which needs the float token embeddings (34 GB for the subset).
- Exhaustive scoring costs grow linearly with the collection; the codes must fit in GPU memory (8.2 GB for 2M documents
  at 4,096 bytes each).
