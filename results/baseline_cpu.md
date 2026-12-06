# CPU baseline: AVX-512 VPOPCNTDQ exact binary similarity

All numbers below were measured on 2026-12-06 on the machine described below. Raw rows are in `results/baseline_cpu.csv`.

## Machine
- CPU: Intel Xeon Platinum 8481C @ 2.70 GHz (Sapphire Rapids, GCP VM). 2 sockets × 52 cores × 2 HT = 208 threads, 2 NUMA nodes (node0 = CPUs 0-51,104-155). L2 is 2 MB per core and L3 is 105 MB per socket. Flags used: avx512f/bw/vl, avx512_vpopcntdq, avx512_vbmi2, avx512ifma. AMX is **not** exposed: the kernel is 5.10 and there are no amx flags in /proc/cpuinfo, so AMX-INT8 could not be used.
- RAM: 1.8 TB. Compiler: gcc 10.2.1. Kernel: 5.10.0-34-cloud-amd64.
- Memory bandwidth, measured with `bench/membw_cpu.cpp` (STREAM-style, 3 × 4.29 GB arrays, NUMA first-touch, best of 10):

| threads (pinning) | copy | triad | read-only sum |
|---|---|---|---|
| 104 (OMP_PROC_BIND=spread, OMP_PLACES=cores) | 355.5 GB/s | 370.3 GB/s | **395.4 GB/s** |
| 208 (spread, threads) | 299.6 GB/s | 330.0 GB/s | 302.1 GB/s |

  STREAM byte counting is used: copy = 16 B/elem, triad = 24 B/elem, read = 8 B/elem. The stores are regular stores, not non-temporal.

## Build and run commands
```bash
B=$BUILD; mkdir -p $B
g++ -O3 -march=native -fopenmp -std=c++17 -o $B/cpu_baseline kernels/cpu_baseline.cpp
g++ -O3 -march=native -fopenmp            -o $B/membw_cpu      bench/membw_cpu.cpp

export OMP_PROC_BIND=close OMP_PLACES=cores           # best config: 104 threads, 1 per physical core
export CPUB_CSV=results/baseline_cpu.csv  # optional: append CSV rows
$B/cpu_baseline 5632 1000000  1024 104
$B/cpu_baseline 5632 10000000 1024 104
$B/cpu_baseline 5632 1000000  256  104
$B/cpu_baseline 5632 1000000  2048 104
# thread sweep (rows in CSV):
OMP_PROC_BIND=close OMP_PLACES=cores   $B/cpu_baseline 5632 1000000 1024 52
OMP_PROC_BIND=close OMP_PLACES=threads $B/cpu_baseline 5632 1000000 1024 208
OMP_NUM_THREADS=104 OMP_PROC_BIND=spread OMP_PLACES=cores $B/membw_cpu
```
Optional environment knobs: `CPUB_QB` sets the queries per register block (defaults: 4 for K=256, 12 for K=1024, 8 for K=2048). `CPUB_LT_KB` sets the library tile size (default 256 KB) and `CPUB_QC_KB` the query chunk (default 32 KB). `CPUB_RUNS` defaults to 3.

## What is measured
- Data comes from a fixed-seed xorshift64 generator (Q seed 1, L seed 2) and is uniformly random, M × N pairs. Each figure is the best of 3 timed runs after 1 warm-up run. pairs/s = M·N / seconds, and bit-ops/s = pairs/s × K.
- (a) **top1**: for each query, argmin over the library of popcount(q XOR l), with ties going to the lowest index. The XOR form is used because it needs no per-pair fixup, whereas the AND form needs |q|+|l|-2c.
- (b) **thresh0.7**: count of pairs with 10·c ≥ 7·(|q|+|l|−c), where c = popcount(q AND l). Only the count is produced. On uniform random data the count is 0, so the work is still dense over all pairs. No popcount-bound pruning is applied, and none is possible here: with |q|,|l| ≈ K/2 the bound min/max is ≥ 0.79 for every pair.
- The timed region excludes data generation and the one-time library re-layout ("index build"). The re-layout is a transpose plus a per-vector popcount and takes 0.004 s for N=1e6, K=1024.
- **Correctness gate** (runs before every benchmark): the SIMD and scalar reference results must match exactly on two cases:
  - M=200, N=5000.
  - M=197, N=5003, which is ragged and so exercises the query-block tails and the masked library tail.

  Both cases include planted near-duplicates and exact duplicate ties. For top-1 the (dist, index) of every query must match, and the threshold counts must match (97 to 100 matches). All cases PASS for K = 256/1024/2048. In addition, 4 queries of each full benchmark run are checked against the scalar reference over the whole library.

## Kernel design (`kernels/cpu_baseline.cpp`)
- **Lane-transposed library.** The library is stored in groups of 8 vectors. zmm word w of a group holds 64-bit word w of all 8 vectors. Each query word is an embedded `{1to8}` memory broadcast. One `vpxorq`/`vpandq` + `vpopcntq` + `vpaddq` processes 8 pair-words, with no horizontal reductions. For K ≥ 1024 this step is written as inline asm, because gcc otherwise hoists the QB·W broadcasts and spills them; the asm form measured 15 to 20% faster. For K=256 the intrinsic form is faster.
- **Top-1 epilogue: 2 uops per 8 pairs.** `vpshldq` forms key = (dist<<32)|index and `vpminuq` merges it. This gives an exact lexicographic (dist, index) minimum, so ties resolve to the lowest index.
- **Threshold epilogue.** `vpmadd52luq` computes x = (2^40 − 7|l| − 7|q|) + 17c, then `vpcmpuq` checks x ≥ 2^40, and a masked add counts the passing pairs.
- **Cache blocking.** One work item is a 256 KB library tile (fits L2) × a ~32 KB query chunk (fits L1). Work items are scheduled with OpenMP `dynamic` across threads. Each thread keeps a per-query best key, and these are merged at the end. W = K/64 is a template parameter, and the word loop is fully unrolled. QB queries × 1 group are register-blocked.
- **Measured ceiling.** The 3 vector uops per zmm word compete for ports 0 and 5, which limits a core to 1.5 cycles per zmm word. On a single core the kernel runs at about 1.0e9 pairs/s for K=1024. With all 104 cores it reaches 7.9e10 pairs/s, which is 1.5e9 zmm words/s per core and corresponds to roughly 2.3 GHz under AVX-512 all-core load.
  - The kernel is compute-bound. The library stream from DRAM is only about 128 MB per pass (~2 GB/s), far below the measured 395 GB/s.
  - Hyperthreading does not help, because the ports are already saturated: 208 threads are 5 to 10% slower than 104.
  - A 256-bit (ymm) variant was slower: 4.0e10 vs 5.2e10 in a microbenchmark.

## Thread / pinning sweep (K=1024, M=5632, N=1e6)
| threads | OMP_PROC_BIND / OMP_PLACES | top1 pairs/s | thresh pairs/s |
|---|---|---|---|
| 52 (one socket) | close / cores | 3.99e10 | 3.72e10 |
| **104** | close / cores | **7.84e10** | **7.60e10** |
| 208 | close / threads | 7.44e10 | 6.87e10 |

Earlier tuning runs gave these results:
- spread/cores and close/cores at 104 threads were identical within noise, at 7.9e10.
- Leaving 208 threads unpinned gave 6.3e10 to 7.0e10.
- The tile size (128/256/512 KB library × 16/32 KB queries) made no difference beyond ±1%.

## FAISS reference (third-party)
`pip install --no-cache-dir --no-deps --target $B/pylib faiss-cpu` installed faiss-cpu 1.16.1 in about 1 s. Its build options are `OPTIMIZE DD AVX2 AVX512 AVX512_SPR AVX512_VPOPCNT`. The benchmark is `IndexBinaryFlat(1024)`, `search(xq, k=1)`, best of 3 after a warm-up, with M=5632, N=1e6, K=1024, run as `PYTHONPATH=$B/pylib python3 $B/faiss_bench.py 5632 1000000 1024 <threads>`. Its results were spot-checked against numpy argmin for 3 queries.

| threads | FAISS top1 pairs/s |
|---|---|
| 52 (close/cores) | **1.99e9** |
| 104 (spread/cores) | 1.60e9 |
| 208 (unpinned) | 1.52e8 |

The custom kernel is about 39× faster than FAISS's best configuration.

## Summary (best CPU config: 104 threads, OMP_PROC_BIND=close, OMP_PLACES=cores; M=5632)
| task | K | N | pairs/s | bit-ops/s |
|---|---|---|---|---|
| top1 | 256 | 1e6 | 2.82e11 | 7.21e13 |
| top1 | 1024 | 1e7 (1e6: 7.84e10) | 7.97e10 | 8.16e13 |
| top1 | 2048 | 1e6 | 3.95e10 | 8.08e13 |
| thresh0.7 | 256 / 1024 / 2048 | 1e6 | 2.50e11 / 7.60e10 / 3.87e10 | 6.39e13 / 7.78e13 / 7.92e13 |
| FAISS IndexBinaryFlat top1 | 1024 | 1e6 | 1.99e9 (52 threads) | 2.04e12 |
