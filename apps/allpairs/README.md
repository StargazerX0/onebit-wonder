# apps/allpairs: exact all-pairs similarity join over binary fingerprints

`allpairs` finds **every** pair (i, j), i < j, among N binary fingerprints whose Tanimoto similarity is at least a
threshold (or whose Hamming distance is at most a threshold). It is brute force: all N(N-1)/2 pairs go through the
H100 1-bit tensor core. There is no index, no approximation and no popcount pruning. The headline run is a self-join of
100 million PubChem ECFP4-1024 fingerprints (5.0e15 pairs): 159.4 s on 8 H100s, 1166.5 s on one.

## How the problem maps to AND + popcount

For two bit vectors a, b the tensor core computes c = popcount(a AND b), the size of the intersection, for a 64 x 128
tile of (query, library) pairs per `wgmma ... b1.b1.and.popc` instruction (K = 1024 bits = 4 instructions per tile).
With the popcounts |a| and |b| precomputed:

- Tanimoto(a, b) = c / (|a| + |b| - c) >= num/den is tested as `c * (num + den) >= num * (|a| + |b|)` in integers, so
  there is no rounding at the threshold.
- Hamming(a, b) = |a| + |b| - 2c (`ham=T` mode).

The library is sorted by popcount and packed into the engine's tile layout (`kernels/bitcore.cuh`). The query set is
the same library (self-join), and only tile pairs on or above the diagonal are launched (q < l inside diagonal tiles).
A fused epilogue tests the threshold in registers and appends hits `(i, j, c)` to a per-launch device buffer. The
per-tile popcount range is used only to skip the slow epilogue path when no pair in a tile can pass; it never skips
the tensor-core work. The library is processed in chunks of `chunk` tiles; with several GPUs, each GPU holds a full copy of the fingerprints
and the GPUs take chunks from a shared counter until all are done.

## Build

From the repository root, `make` puts the binaries in `$BUILD` (default `build/`). This app uses:

| binary | source |
|---|---|
| `allpairs` | `apps/allpairs/allpairs.cu` |
| `gen_synth` | `apps/allpairs/gen_synth.cpp` |

Single target by hand: `nvcc -O3 -std=c++17 -arch=sm_90a -Xcompiler -fopenmp,-march=native -o $BUILD/allpairs apps/allpairs/allpairs.cu`.

## Quick run on synthetic data (no download)

`gen_synth` writes sparse 1024-bit fingerprints (20-79 random bits set) in the same 128-byte-per-row format as the real
data. Every third row is a copy of the previous row with 0-11 random bit flips, so there are always pairs above
Tanimoto 0.8. `verify=1` recomputes all pairs on the CPU and compares the complete hit lists.

```bash
$BUILD/gen_synth /tmp/synth.bin 1000000
$BUILD/allpairs /tmp/synth.bin 1000000 num=8 den=10 verify=1
```

Expected output (synthetic data, not a benchmark; 1x H100, measured 2026-12-06; the GPU part takes well under a second,
the CPU check about 1-2 minutes on 208 threads):

```
wrote 1000000 fingerprints (128000000 bytes) to /tmp/synth.bin
loaded 1000000 x 1024-bit fingerprints (mean popcount 49.9, min 17, max 90), sorted + packed in 0.2 s
ALL-PAIRS: N=1000000 K=1024 Tanimoto>=num/den (num=8 den=10)  GPUs=1  time 0.132 s  pairs 5.0000e+11  -> 3.7755e+12 pairs/s (3.7755e+12 per GPU)  hits=292645  stored=292645  overflowed_chunks=0
hit histogram (Tanimoto bin : count):  [0.80,+0.05) : 47495  [0.85,+0.05) : 80572  [0.90,+0.05) : 79296  [0.95,+0.05) : 57417  [1.00] : 27865
VERIFY (CPU brute force, 95.4 s, 5.243e+09 pairs/s on 208 threads): reference hits 292645, GPU hits 292645 -> IDENTICAL
```

The hit count and histogram are deterministic for a given N and seed; times depend on the machine. For a faster check
use a smaller N (e.g. 200000); `verify=1` is meant for N up to about 1e6.

## Options

```
allpairs fp.bin N [key=value ...]
  k=1024            bits per fingerprint (file has k/8 bytes per row)
  num=4 den=5       Tanimoto >= num/den
  ham=T             instead of Tanimoto: Hamming distance <= T (the third field of each hit is then the distance)
  gpus=0            comma-separated list of GPUs, e.g. gpus=0,1,2,3,4,5,6,7
  chunk=4096        library tiles per launch
  cap=67108864      hit-buffer entries per launch (see "Hit buffer" below)
  W=1 LG=2          kernel shape parameters
  verify=1          CPU brute force over all pairs, compare complete hit lists (N up to ~1e6)
  sample=1000000    re-check this many random pairs, and up to this many stored hits, on the CPU
  out=hits.bin      write hits: uint32 i, uint32 j (original row ids, i < j), int32 c per hit
  csv=file.csv      append one summary row
```

## Real data: PubChem ECFP4-1024

The real data are 1024-bit Morgan radius-2 (ECFP4-like) fingerprints computed with RDKit from the first 100,013,788
lines of PubChem `CID-SMILES.gz` (release of 2026-12-05); 13,788 lines failed to parse or timed out and were skipped,
leaving exactly 100,000,000 molecules. Download, fingerprint parameters, file format, checksums and the exact build
commands are in **[DATA.md](DATA.md)** (needs RDKit, numpy and `pigz`; about 7 minutes on 100 processes).

License: NCBI places no restrictions on the use or distribution of PubChem data, but individual submitters may claim
rights in parts of it; DATA.md quotes the NCBI policy text. No PubChem data are included in this repository.

### Commands for the measured runs

```bash
FP=$DATA/fp
# 1e6, Tanimoto >= 0.8, complete CPU comparison
$BUILD/allpairs $FP/pubchem_ecfp4_1024_10M.bin 1000000 num=8 den=10 verify=1 sample=1000000
# 1e7, Tanimoto >= 0.9, 1 GPU and 8 GPUs
$BUILD/allpairs $FP/pubchem_ecfp4_1024_10M.bin 10000000 num=9 den=10 W=2 LG=6 gpus=0 sample=1000000
$BUILD/allpairs $FP/pubchem_ecfp4_1024_10M.bin 10000000 num=9 den=10 W=2 LG=6 gpus=0,1,2,3,4,5,6,7
# 1e8, Tanimoto >= 0.9, 8 GPUs and 1 GPU (needs a 2^30-entry hit buffer, see "Limitations")
$BUILD/allpairs $FP/pubchem_ecfp4_1024_100M.bin 100000000 num=9 den=10 gpus=0,1,2,3,4,5,6,7 chunk=2048 cap=1073741824 sample=1000000
$BUILD/allpairs $FP/pubchem_ecfp4_1024_100M.bin 100000000 num=9 den=10 gpus=0 chunk=2048 cap=1073741824 sample=1000000
```

Expected output of the 8-GPU 1e8 run (`results/allpairs_100M_8gpu.txt`):

```
loaded 100000000 x 1024-bit fingerprints (mean popcount 44.9, min 1, max 339), sorted + packed in 14.3 s
ALL-PAIRS: N=100000000 K=1024 Tanimoto>=num/den (num=9 den=10)  GPUs=8  time 159.426 s  pairs 5.0000e+15  -> 3.1362e+13 pairs/s (3.9203e+12 per GPU)  hits=1951224901  stored=1951224901  overflowed_chunks=0
hit histogram (Tanimoto bin : count):  [0.90,+0.05) : 952049826  [0.95,+0.05) : 400763384  [1.00] : 598411691
SAMPLE CHECK: 1000000 random pairs re-computed on CPU (2 of them hits): 0 disagreements; 1000000 stored hits re-computed: 0 wrong -> OK
```

## Measured results

Hardware: NVIDIA H100 80GB HBM3 (SXM, 132 SMs), driver 550.90.07, CUDA 12.4; host 2x Intel Xeon Platinum 8481C
(104 cores / 208 threads). Measured 2026-12-06. Time = the GPU join including copying the hits back to the host; it
excludes reading the file and the popcount sort + packing (14-18 s at 1e8, printed on the "loaded" line).

| N | pairs | threshold | GPUs | time | pairs/s | hits | check | raw file |
|---|---|---|---|---|---|---|---|---|
| 1e6 | 5.0e11 | Tanimoto >= 0.8 | 1 | 0.155 s | 3.22e12 | 965,462 | complete hit list identical to CPU brute force (83.0 s, 208 threads); 1e6 random pairs 0 disagreements | `results/allpairs_verify_1M.txt` |
| 1e7 | 5.0e13 | >= 0.9 | 1 | 12.55 s | 3.98e12 | 9,315,878 | 1e6 random pairs + 1e6 stored hits re-computed: 0 errors | `results/allpairs.csv`, `results/allpairs_10M_t090.txt` |
| 1e7 | 5.0e13 | >= 0.9 | 8 | 2.165 s | 2.31e13 | 9,315,878 | same hit count | `results/allpairs.csv` |
| **1e8** | **5.0e15** | >= 0.9 | **8** | **159.4 s** | **3.14e13** (3.92e12 per GPU) | 1,951,224,901 | 1e6 random pairs: 0 disagreements; 1e6 stored hits re-computed: 0 wrong | `results/allpairs_100M_8gpu.txt` |
| 1e8 | 5.0e15 | >= 0.9 | 1 | 1166.5 s (19.4 min) | 4.29e12 | 1,951,224,901 (same) | same, 0 disagreements | `results/allpairs_100M_1gpu.txt` |

The 1e6 subset is the first 1e6 rows of the 10M file (mean popcount 37.8); 1e7 and 1e8 are the first 1e7 / all 1e8
rows. All five rows are also in `results/allpairs.csv` (together with the overflowed first 1e8 run, see below).

- Hit distribution at 1e8: 952 million pairs in [0.90, 0.95), 401 million in [0.95, 1.0), 598 million with Tanimoto 1.0
  (identical fingerprints: PubChem contains many stereoisomers, isotopologues and salts with the same ECFP4).
- Comparison with other ways to compute the same pairs (K = 1024, same machine; details in `docs/results.md`): a CPU
  AVX-512 VPOPCNTDQ brute force on 104 threads does 7.6-8.0e10 pairs/s (`results/baseline_cpu.csv`), so one H100 at
  3.9-4.3e12 pairs/s is about 50-56x and 8 H100s about 400x faster; a CUDA-core `popc(a & b)` kernel on the same GPU with
  the same kind of epilogue does 1.24e11 pairs/s (raw output not kept; see `docs/results.md`), so the tensor core is
  about 32-36x faster; the INT8 tensor core with bits expanded to bytes has a register-level peak of 9.71e14 MAC/s
  (`docs/results.md`), i.e. at most 9.5e11 pairs/s at K = 1024 before any epilogue (and 8x the memory), so the 1-bit path
  is at least 4-5x faster.

### How the results were verified

- **1e6**: `verify=1` computes all 5e11 pairs on the CPU and compares the complete, sorted hit lists: identical.
- **1e7 and 1e8**: a full CPU comparison is too slow, so `sample=1000000` re-computes 1e6 uniformly random pairs on the
  CPU (any pair the CPU puts above the threshold must be in the GPU list and vice versa) and re-computes 1e6 stored hits
  (evenly spaced through the hit list; each must really pass the threshold, with the right intersection count). Both checks gave 0 errors. The 1-GPU and
  8-GPU 1e8 runs report the same hit count. This is a sampling check, not a proof of completeness at 1e7/1e8.

## Limitations

- **Multi-GPU scaling is not linear.** At 1e8, 8 GPUs are 7.3x faster than one (1166.5 s -> 159.4 s). At 1e7 the
  speedup is lower: 12.55 s -> 2.165 s = 5.8x with the runs in `results/allpairs.csv`. (A single-GPU 1e7 time of 11.2 s
  / 4.46e12 pairs/s, which would make it 5.2x, is in the original measurement notes, but its raw output was not kept.)
  Every GPU loads its own full copy of the library, and the triangular blocks are not of equal size.
- **Sparse fingerprints give no speedup.** PubChem ECFP4 has on average 44.9 of 1024 bits set, but the tensor core does
  dense work, so every pair costs the same. CPU tools of the chemfp kind prune candidates with popcount bounds and can do
  much less work at high thresholds; this engine does no such pruning (it uses the bound only to skip the slow epilogue
  path).
- **Hit buffer size.** The hit list is stored in a fixed per-launch buffer (`cap`). The first 1e8 run used a 2^28-entry
  (268 million) buffer sized from the *average* hit rate. One block produced more than 268 million hits (a cluster of
  about 30,000 identical fingerprints alone gives 4.5e8 pairs), so **the hit count was correct but about 63 million hits
  were not stored** (the list was incomplete) and the sample check was skipped. The run reports this as
  `overflowed_chunks=1`; its raw output is kept in `results/allpairs_100M_8gpu_run1_overflow.txt` (154.8 s, stored=1,887,789,506
  of 1,951,224,901). The rerun with `cap=1073741824` (2^30) and `chunk=2048` had no overflow. On data with heavy
  duplicate clusters, check `overflowed_chunks` and raise `cap`; automatic splitting of an overflowing block is not
  implemented.
- The whole library must fit in host memory and in every GPU's memory (12.8 GB at 1e8 x 1024 bits), plus the hit
  buffer (2^30 entries x 16 bytes = 17 GB on each GPU in the 1e8 run) and the collected hit list in host memory
  (1.95e9 hits x 16 bytes = 31 GB at 1e8).
- Only exact thresholds are supported (Tanimoto >= num/den or Hamming <= T); no top-k per row in this app.
- Measured only on H100 (sm_90a); see `docs/results.md` for what was not tested.
