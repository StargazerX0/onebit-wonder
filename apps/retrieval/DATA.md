# Data for `retrieve`: Cohere embed-english-v3 vectors of MS MARCO v2.1

## Source and license

- Dataset: `CohereLabs/msmarco-v2.1-embed-english-v3` (https://huggingface.co/datasets/CohereLabs/msmarco-v2.1-embed-english-v3),
  Cohere Embed English v3 embeddings of the MS MARCO v2.1 segmented passages, 1024-d, stored as float16.
- License (dataset card): "The embeddings are provided as Apache 2.0. The text data, qrels etc. are provided following the
  license of MSMARCO v2.1". Only the embeddings are used here (no passage text, no qrels). MS MARCO itself is licensed for
  non-commercial research purposes only. No data are included in this repository.
- Files used: `passages_npy/msmarco_v2.1_doc_segmented_00.npy` ... `_07.npy` (float16, 14,799,413 rows in total).

## What `prepare_data.py` produces

All files are raw little-endian, row-major, no header, written to `--out` (default `$BITCORE_DATA/retrieval`,
`BITCORE_DATA` defaults to `./data`):

| file | shape / type | content |
|---|---|---|
| `base_{1M,10M}.f32` | N x 1024 float32 | global rows [0, N) of the `.npy` files in file order; float16 -> float32, L2-normalised |
| `queries.f32` | 10,000 x 1024 float32 | 10,000 passage vectors sampled without replacement (numpy `default_rng(20261206)`) from rows [10,000,000, 14,799,413), i.e. disjoint from every base set; L2-normalised. These are passage vectors, **not real user queries**. |
| `queries_src_rows.i64` | 10,000 int64 | source row of each query |
| `gt_{1M,10M}.i32` | 10,000 x 100 int32 | exact top-100 by float32 inner product (FAISS `IndexFlatIP`), best first |
| `gt_dist_{1M,10M}.f32` | 10,000 x 100 float32 | the corresponding inner products |
| `meta_{tag}.json`, `meta.json` | | full provenance (source rows, seed, FAISS version, tie diagnostics) |

`retrieve` reads `base_*.f32`, `queries.f32` and `gt_*.i32` directly. Sizes: `base_1M.f32` 4.1 GB, `base_10M.f32` 41 GB.

## Commands

```bash
python3 -m venv venv_retrieval && venv_retrieval/bin/pip install numpy faiss-cpu==1.16.1 hnswlib==0.8.0 huggingface_hub
PY=venv_retrieval/bin/python
export BITCORE_DATA=$DATA
# download the eight passages_npy files (about 30 GB of float16), e.g. with huggingface_hub
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('CohereLabs/msmarco-v2.1-embed-english-v3', repo_type='dataset', allow_patterns=['passages_npy/msmarco_v2.1_doc_segmented_0[0-7].npy'], local_dir='$DATA/retrieval/raw')"
$PY apps/retrieval/prepare_data.py --n 1000000  --tag 1M
$PY apps/retrieval/prepare_data.py --n 10000000 --tag 10M
# CPU baselines (results merged into results/retrieval_hnsw.csv)
$PY apps/retrieval/hnsw_baseline.py --tag 1M  --lib faiss
$PY apps/retrieval/hnsw_baseline.py --tag 1M  --lib hnswlib
$PY apps/retrieval/hnsw_baseline.py --tag 1M  --lib flat
$PY apps/retrieval/hnsw_baseline.py --tag 10M --lib faiss
$PY apps/retrieval/hnsw_baseline.py --tag 10M --lib flat
```

`prepare_data.py` takes `--raw DIR` (default `$BITCORE_DATA/retrieval/raw/passages_npy`) and `--out DIR`;
`hnsw_baseline.py` takes `--data DIR` and `--csv FILE`.

## Baseline setup (as measured)

- CPU: 2x Intel Xeon Platinum 8481C (Sapphire Rapids), 104 physical cores / 208 threads, 2 NUMA nodes, 1.8 TB RAM. No GPU.
- Software: Python 3.10.17, faiss-cpu 1.16.1 from pip (dynamic dispatch reaches AVX512_SPR), hnswlib 0.8.0, numpy 2.2.6.
- Index parameters: M=32, efConstruction=200 for both FAISS `IndexHNSWFlat` (inner product) and hnswlib (`space="ip"`).
- Builds used 208 threads: FAISS 59.2 s at 1M and 1117.6 s at 10M; hnswlib 29.8 s at 1M. hnswlib at 10M was not run.
  The 10M build overlapped other jobs (1-minute load average up to ~270), so treat its build time as pessimistic.
- Search: "batch" = one search call over all 10,000 queries with T threads (T = 104 and 208); "threads=1" = the same
  10,000 queries with 1 thread. Within a run each QPS number is the best of 3 repetitions.
- 104 and 208 threads perform about the same for batched HNSW search. For the exact `IndexFlatIP` search, 104 threads
  give 2.2x the QPS of 208 threads at 1M (848.7 vs 386.8 QPS).
- The machine was shared with other jobs during both measurement runs (load average roughly 15-150), and the second run
  was mostly slower than the first. Both runs are kept (`results/retrieval_hnsw_run1.csv`, `results/retrieval_hnsw_run2.csv`);
  the README uses the faster of the two for every configuration.
