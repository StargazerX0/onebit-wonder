# apps/retrieval: binary embedding search with exact Hamming top-k' and float re-ranking

`retrieve` answers nearest-neighbour queries over float embeddings without any index:

1. **Sign-binarize** every 1024-d float vector to 1024 bits (bit d = 1 if component d > 0).
2. **Exact Hamming top-k'** of each query against the whole library on the H100 1-bit tensor core (exhaustive scan).
3. **Re-rank** the k' candidates with the original float vectors (inner product, on the GPU) and return the top 10.

It is compared with CPU graph indexes (FAISS HNSW, hnswlib) on Cohere embed-english-v3 vectors of MS MARCO v2.1 passages.
The engine's advantage is **batch throughput**: with 10,000 queries per batch it reaches recall@10 = 0.993 at 98,587
QPS on 10 million vectors (1 H100), against 8,370 QPS for FAISS HNSW on 104 CPU cores at recall 0.990. For single
queries or small batches it has no advantage (see Limitations).

## How the problem maps to AND + popcount

For sign codes a, b the Hamming distance is |a| + |b| - 2 popcount(a AND b). The tensor core produces popcount(a AND b)
for 64 queries x 128 library vectors per tile; the library popcounts |b| are precomputed and the library is sorted by
popcount. The engine's exact top-k kernel (`kernels/bitcore_topk.cuh`) keeps per-query candidate buffers with a
running bound, so the result is the exact set of the k' smallest Hamming distances, not an approximation. Smaller Hamming distance between sign codes approximates larger cosine similarity, which is why a float
re-rank of a few hundred candidates recovers most of the exact float top-10.

End-to-end QPS covers query upload (pinned memory), binarization on the GPU, the top-k' scan, the float re-rank and the
download of the top-10. "Index build" is only binarize + popcount sort + pack + upload of the codes.

## Build

From the repository root, `make` puts the binaries in `$BUILD` (default `build/`). This app uses:

| binary | source |
|---|---|
| `retrieve` | `apps/retrieval/retrieve.cu` |
| `gen_synth_retrieval` | `apps/retrieval/gen_synth.cpp` (synthetic data, no download) |

Python scripts (data preparation, CPU baselines, plot): `prepare_data.py`, `hnsw_baseline.py`, `plot_qps_recall.py`;
they need numpy, faiss-cpu, hnswlib and matplotlib.

## Quick run on synthetic data (no download)

`gen_synth_retrieval outdir [N] [D] [Q] [C] [sigma] [seed]` writes clustered random unit vectors (C cluster centres,
each vector = normalize(centre + sigma * gaussian noise / sqrt(D))) as `base.f32` and `queries.f32`, plus the exact float
top-100 ground truth `gt.i32` computed by CPU brute force. This tests the pipeline end to end; recall and QPS on this
data say nothing about real embeddings.

```bash
mkdir -p /tmp/ret
$BUILD/gen_synth_retrieval /tmp/ret 200000 1024 1000
$BUILD/retrieve /tmp/ret/base.f32 200000 1024 /tmp/ret/queries.f32 1000 /tmp/ret/gt.i32 kprimes=10,50,100,500
```

Expected output (synthetic data, not a benchmark; 1x H100, measured 2026-12-06):

```
wrote /tmp/ret/{base.f32 (200000 x 1024), queries.f32 (1000 x 1024), gt.i32 (1000 x 100)}; C=1000 sigma=1.00 seed=1; 3.1 s on 208 threads
N=200000 D=1024 (K=1024 bits) Q=1000 batch=1000 | binarize+sort+pack+upload codes: 0.06 s (no index)
binary + float rerank  k'=10    recall@10=0.2515  QPS=1046403  (0.96 ms per 1000-query batch; 2.093e+11 Hamming comparisons/s)  retried_batches_overflow=0
binary + float rerank  k'=50    recall@10=0.6757  QPS=789632  (1.27 ms per 1000-query batch; 1.579e+11 Hamming comparisons/s)  retried_batches_overflow=0
binary + float rerank  k'=100   recall@10=0.8922  QPS=704854  (1.42 ms per 1000-query batch; 1.410e+11 Hamming comparisons/s)  retried_batches_overflow=0
binary + float rerank  k'=500   recall@10=1.0000  QPS=304568  (3.28 ms per 1000-query batch; 6.091e+10 Hamming comparisons/s)  retried_batches_overflow=0
binary only (no rerank) k'=10    recall@10=0.2515  QPS=1495946  (0.67 ms per 1000-query batch; 2.992e+11 Hamming comparisons/s)  retried_batches_overflow=0
```

The recall values are deterministic for a given generator seed; with this much noise the sign codes alone are a weak
ranking (recall 0.25 at k' = 10), and the float re-rank of k' = 500 candidates recovers the exact top-10.

## Options

```
retrieve base.f32 N D queries.f32 Q gt.i32 [key=value ...]
  base.f32 / queries.f32   N x D / Q x D float32, row-major, no header
  gt.i32                   Q x 100 int32 exact top-100 ids (only the first 10 are used for recall@10)
  gpu=0                    GPU index
  batch=Q                  queries per batch (default: all Q at once; the last batch may be partial)
  kprimes=10,20,50,100,200,500,1000,2000   candidate counts k' to sweep
  reps=3                   timed repetitions per k' (best is reported, after one warm-up pass)
  csv=file.csv             append one row per k'
  prof=1                   also print the time split upload+binarize / top-k' / re-rank+download
```

## Real data

Cohere Embed English v3 vectors of the MS MARCO v2.1 segmented passages (`CohereLabs/msmarco-v2.1-embed-english-v3`
on Hugging Face; the embeddings are Apache-2.0, the underlying MS MARCO text is licensed for non-commercial research
only). Library = the first 1,000,000 or 10,000,000 passage vectors; queries = 10,000 other passage vectors from rows
beyond the first 10M (disjoint from the library); ground truth = exact float32 inner-product top-100 (FAISS
`IndexFlatIP`). Download, preparation and baseline commands: **[DATA.md](DATA.md)**.

### Commands for the measured runs

```bash
R=$DATA/retrieval
$BUILD/retrieve $R/base_1M.f32 1000000 1024 $R/queries.f32 10000 $R/gt_1M.i32 gpu=0 \
  kprimes=10,15,20,30,50,75,100,150,200,300,500,1000,2000 csv=results/retrieval_bitcore.csv
$BUILD/retrieve $R/base_10M.f32 10000000 1024 $R/queries.f32 10000 $R/gt_10M.i32 gpu=0 \
  kprimes=10,15,20,30,50,75,100,150,200,300,500,1000,2000 csv=results/retrieval_bitcore.csv
python3 apps/retrieval/plot_qps_recall.py        # -> results/retrieval_qps_recall.png / .svg
```

The 10M run keeps 41 GB of float vectors (for the re-rank) plus 1.28 GB of codes on the GPU, and loads the 41 GB
float file into host memory. Expected output: `results/retrieval_bitcore_1M.txt` and `results/retrieval_bitcore_10M.txt`, e.g.

```
N=10000000 D=1024 (K=1024 bits) Q=10000 batch=10000 | binarize+sort+pack+upload codes: 11.95 s (no index)
...
binary + float rerank  k'=500   recall@10=0.9932  QPS=98587  (101.43 ms per 10000-query batch; 9.859e+11 Hamming comparisons/s)  retried_batches_overflow=0
```

## Measured results

Engine: 1x NVIDIA H100 80GB HBM3, CUDA 12.4. CPU baselines: same machine, 2x Intel Xeon Platinum 8481C (104 cores /
208 threads), 104 search threads (faster than 208 here). Both sides get the same 10,000 queries as one batch.
Measured 2026-12-06.

![QPS vs recall@10](../../results/retrieval_qps_recall.png)

**N = 1,000,000** (engine: `results/retrieval_bitcore.csv`, `results/retrieval_bitcore_1M.txt`; CPU: `results/retrieval_hnsw.csv`,
`results/retrieval_hnsw_run1.csv`, `results/retrieval_hnsw_run2.csv`)

| method | parameter | recall@10 | QPS (end to end) |
|---|---|---|---|
| engine, binary only (no re-rank) | k'=10 | 0.557 | 1,337,179 |
| engine + float re-rank | k'=50 | 0.880 | 691,449 |
| engine + float re-rank | k'=100 | 0.939 | 522,095 |
| engine + float re-rank | k'=200 | 0.971 | 391,611 |
| engine + float re-rank | k'=500 | 0.991 | 261,662 |
| engine + float re-rank | k'=1000 | 0.9966 | 167,239 |
| FAISS HNSW (M=32) | efSearch=32 / 64 / 128 / 256 / 512 | 0.934 / 0.968 / 0.987 / 0.994 / 0.998 | 76,615 / 44,140 / 25,382 / 12,575 / 6,902 |
| hnswlib (M=32) | efSearch=64 / 256 | 0.953 / 0.990 | 35,638 / 11,058 |
| FAISS exact float brute force (CPU, `IndexFlatIP`) | - | 1.0 | 849 |

**N = 10,000,000** (engine: `results/retrieval_bitcore.csv`, `results/retrieval_bitcore_10M.txt`; CPU: same files as above)

| method | parameter | recall@10 | QPS (end to end) |
|---|---|---|---|
| engine, binary only (no re-rank) | k'=10 | 0.608 | 340,350 |
| engine + float re-rank | k'=50 | 0.916 | 239,060 |
| engine + float re-rank | k'=100 | 0.959 | 196,920 |
| engine + float re-rank | k'=200 | 0.981 | 153,003 |
| engine + float re-rank | k'=500 | 0.993 | 98,587 |
| engine + float re-rank | k'=1000 | 0.997 | 71,512 |
| engine + float re-rank | k'=2000 | 0.9988 | 42,458 |
| FAISS HNSW (M=32) | efSearch=32 / 64 / 128 / 256 / 512 / 1024 | 0.930 / 0.963 / 0.981 / 0.990 / 0.995 / 0.998 | 43,885 / 26,078 / 15,548 / 8,370 / 4,445 / 2,516 |

**Preparation / index build**

| | 1M | 10M |
|---|---|---|
| engine: binarize + sort + pack + upload (no index) | 0.19 s | 11.95 s (other jobs were running on the CPU) |
| FAISS HNSW build, M=32, efConstruction=200, 208 threads | 59.2 s | 1117.6 s |
| hnswlib build, same parameters | 29.8 s | not run |

Batch latency of the engine (10,000 queries): 19.15 ms at 1M, k'=100 up to 235.52 ms at 10M, k'=2000
(`results/retrieval_bitcore_*.txt`). Single-thread HNSW (one query after another, `threads=1` rows of
`results/retrieval_hnsw.csv`) runs at 185-6,033 QPS for efSearch 1024 down to 10.

## Limitations and fairness notes

- **The advantage is batch throughput only.** The engine scans the whole library for every batch, which is bound by
  HBM bandwidth when the batch is small. With 64 queries per batch (1M library, k'=100) it reached about 95,000 QPS
  (0.68 ms per batch; this run's raw output was not kept in `results/`), and for single queries it has **no advantage**
  over HNSW. The tables above are 10,000-query batches on both sides.
- **The queries are held-out passages, not real user queries** ("passage finds passage"); real query distributions
  may behave differently.
- **Binary codes alone are not enough.** Without re-ranking, recall@10 is only 0.56 (1M) / 0.61 (10M) at k' = 10;
  k' of about 100 plus float re-rank is needed to reach 0.94-0.96.
- **The float vectors for the re-rank are in GPU memory too**: 1e7 x 1024 x 4 B = 41 GB, plus 1.28 GB of codes. At
  1e8 vectors the float data no longer fit on one GPU and the re-rank would have to read from host memory (not
  implemented).
- **No GPU graph index was measured.** cuVS CAGRA (or any GPU ANN index) was not tried; the baselines are CPU only.
- **HNSW numbers are noisy.** Both HNSW measurement runs were taken while other jobs were running on the machine (load
  average roughly 15-150); each configuration in the tables is the faster of the two runs (`results/retrieval_hnsw_run1.csv`,
  `results/retrieval_hnsw_run2.csv`), and the second run was mostly slower. Doubling every HNSW number would not change
  which side is faster at a given recall.
- **hnswlib was not run at 1e7**, only at 1e6.
- At large k' (>= 1000) the per-round sort/compaction of the top-k kernel dominates (1M library, k'=1000: top-k about
  43 ms and re-rank 16 ms per batch versus about 2 ms for the plain scan; from the `prof=1` breakdown, raw output not
  kept). At 1e7 and k' <= 100 the engine does 2-3e12 Hamming comparisons/s, below the 5e12 of a plain top-1 scan, for
  the same reason.
- `retrieve` loads the whole float library into host and GPU memory; inputs must be L2-normalised if inner product is
  meant as cosine similarity.
