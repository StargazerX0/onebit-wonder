# Experiment: BitNet-style ternary linear layer on the 1-bit tensor core

**Result: does not pay off.** With ternary weights and 8-bit activations (the BitNet b1.58 setting) the 1-bit
tensor core path reaches 0.65x the throughput of cuBLAS FP16 on the same GPU. Only with 1-bit activations does it
beat FP16, by 1.2–1.5x, and it stays below the INT8 tensor-core peak in every configuration. See
[Conclusion / limitations](#conclusion--limitations) for why.

## Question

The H100's 1-bit tensor-core mode (`wgmma ... b1.b1.and.popc`) has a peak about 7.9x higher than INT8 in MAC/s
(7.7e15 bit-MAC/s, `results/microbench.csv`, vs 9.71e14 INT8 MAC/s, `results/microbench_int8.csv`). BitNet-style
networks use ternary weights {−1, 0, +1}. Can a ternary linear layer `y = W x` be computed faster on the 1-bit
tensor core than with FP16 or INT8 GEMM?

## Method and AND+popcount mapping

* Weights: `W = Wp − Wn` with two bit masks (Wp = positions of +1, Wn = positions of −1).
* Activations: B-bit integers split into B bit planes, `x = Σ_b s_b 2^b x_b` (signed two's complement for B > 1, with
  `s_b = −1` for the sign plane; {0, 1} for B = 1).
* Then `y = Σ_b s_b 2^b ( popc(x_b AND Wp_j) − popc(x_b AND Wn_j) )`: **2·B** 1-bit GEMM elements per ternary MAC.
  For binary ±1 weights (`mode=binary`) `y = 2·popc(x AND Wp) − popc(x)` per plane: B elements per MAC.
* Wp_j and Wn_j are stored as adjacent library columns (2j, 2j+1), so both land in the same thread's accumulators;
  the subtraction and the 2^b weighting are fused in registers. Only the final M x Nout int32 result is written.
* The run includes, on the same shapes, cuBLAS FP16 GEMM (tensor cores) and FP32 SGEMM. Times are the best of
  `reps` (default 5) launches after a warm-up.
* Correctness: the GPU output is compared element-exactly with a CPU integer reference on every (M/256)-th row
  (256 rows; all rows if M < 512) x all Nout outputs.

## Build and run

```bash
make experiments                                  # -> $BUILD/bitlinear (links cuBLAS)
# or: nvcc -O3 -std=c++17 -arch=sm_90a -Xcompiler -fopenmp,-march=native -o $BUILD/bitlinear experiments/bitlinear/bitlinear.cu -lcublas

# usage: bitlinear M Nout Kin B [mode=ternary|binary] [reps=5] [check=1] [gpu=0] [csv=file]
$BUILD/bitlinear 65536 2560 2560 8 mode=ternary            # one row of the table below
# the published table (appends to results/bitlinear.csv):
for B in 1 2 4 8; do $BUILD/bitlinear 65536 2560 2560 $B mode=ternary csv=results/bitlinear.csv; done
for B in 1 8;     do $BUILD/bitlinear 65536 2560 2560 $B mode=binary  csv=results/bitlinear.csv; done
$BUILD/bitlinear 65536 6912 2560 8 mode=ternary csv=results/bitlinear.csv
for B in 1 8;     do $BUILD/bitlinear 4096 2560 2560 $B mode=ternary  csv=results/bitlinear.csv; done
```

Everything is synthetic (random weights and activations); no data is needed. Requires an H100 (sm_90a), CUDA 12.x
and cuBLAS.

Quick run, real output (small shape, 1x H100 80GB, CUDA 12.4, shared machine, 2026-12-06):

```
$ $BUILD/bitlinear 4096 2560 2560 8 mode=ternary
bitlinear ternary W, 8-bit act: M=4096 Nout=2560 Kin=2560  qSplit=26  0.124 ms  2.169e+14 MAC/s  (= 3.470e+15 bit-MAC/s on the tensor core, 16 bit-GEMM elements per MAC)
  check vs CPU integer reference: 655360 outputs compared, 0 mismatches -> EXACT
  cuBLAS FP16 GEMM (tensor core): 0.105 ms  2.560e+14 MAC/s   |  cuBLAS SGEMM FP32: 1.344 ms  1.997e+13 MAC/s
  1-bit path vs FP16 cuBLAS: 0.85x   vs INT8 wgmma peak (9.71e14 MAC/s, register-only microbenchmark, upper bound): 0.22x
$ $BUILD/bitlinear 4096 2560 2560 1 mode=ternary
bitlinear ternary W, 1-bit act: M=4096 Nout=2560 Kin=2560  qSplit=26  0.063 ms  4.275e+14 MAC/s  (= 8.550e+14 bit-MAC/s on the tensor core, 2 bit-GEMM elements per MAC)
  check vs CPU integer reference: 655360 outputs compared, 0 mismatches -> EXACT
  cuBLAS FP16 GEMM (tensor core): 0.103 ms  2.615e+14 MAC/s   |  cuBLAS SGEMM FP32: 1.349 ms  1.989e+13 MAC/s
  1-bit path vs FP16 cuBLAS: 1.63x   vs INT8 wgmma peak (9.71e14 MAC/s, register-only microbenchmark, upper bound): 0.44x
$ $BUILD/bitlinear 65536 2560 2560 8 mode=ternary
bitlinear ternary W, 8-bit act: M=65536 Nout=2560 Kin=2560  qSplit=26  1.571 ms  2.734e+14 MAC/s  (= 4.374e+15 bit-MAC/s on the tensor core, 16 bit-GEMM elements per MAC)
  check vs CPU integer reference: 655360 outputs compared, 0 mismatches -> EXACT
  cuBLAS FP16 GEMM (tensor core): 1.064 ms  4.037e+14 MAC/s   |  cuBLAS SGEMM FP32: 16.231 ms  2.646e+13 MAC/s
  1-bit path vs FP16 cuBLAS: 0.68x   vs INT8 wgmma peak (9.71e14 MAC/s, register-only microbenchmark, upper bound): 0.28x
```

Small shapes are noisy on a shared GPU (compare the M = 4096 rows of the published table: 0.76x and 1.49x).

## Results (`results/bitlinear.csv`; 1x NVIDIA H100 80GB HBM3, CUDA 12.4, measured 2026-12-06)

All rows: output element-exact vs the CPU integer reference (`exact = 1`).

| weights | act bits | M x Nout x Kin | 1-bit path ms | 1-bit path MAC/s | cuBLAS FP16 ms | cuBLAS FP16 MAC/s | cuBLAS FP32 MAC/s | vs FP16 |
|---|---|---|---|---|---|---|---|---|
| ternary | 8 | 65536 x 2560 x 2560 | 1.547 | 2.78e14 | 1.002 | 4.29e14 | 2.68e13 | **0.65x** |
| ternary | 4 | 65536 x 2560 x 2560 | 0.894 | 4.81e14 | 1.008 | 4.26e14 | 2.65e13 | 1.13x |
| ternary | 2 | 65536 x 2560 x 2560 | 0.827 | 5.19e14 | 1.006 | 4.27e14 | 2.66e13 | 1.22x |
| ternary | 1 | 65536 x 2560 x 2560 | 0.821 | 5.23e14 | 1.005 | 4.27e14 | 2.62e13 | 1.22x |
| binary ±1 | 8 | 65536 x 2560 x 2560 | 1.188 | 3.62e14 | 1.007 | 4.27e14 | 2.66e13 | 0.85x |
| binary ±1 | 1 | 65536 x 2560 x 2560 | 0.745 | 5.76e14 | 1.147 | 3.74e14 | 2.59e13 | **1.54x** |
| ternary | 8 | 65536 x 6912 x 2560 | 4.395 | 2.64e14 | 2.650 | 4.38e14 | 2.69e13 | 0.60x |
| ternary | 8 | 4096 x 2560 x 2560 | 0.120 | 2.23e14 | 0.091 | 2.95e14 | 2.15e13 | 0.76x |
| ternary | 1 | 4096 x 2560 x 2560 | 0.060 | 4.47e14 | 0.090 | 3.00e14 | 2.15e13 | 1.49x |

"vs FP16" = cuBLAS FP16 time / 1-bit path time, computed from the CSV. INT8 tensor-core reference: 9.71e14 MAC/s
register-only wgmma microbenchmark peak (`results/microbench_int8.csv`), an upper bound rather than a GEMM; every
1-bit row is below it. No cuBLAS/cuBLASLt INT8 GEMM was measured.

## Conclusion / limitations

* **Does not pay off** for the BitNet b1.58 setting: ternary weights x 8-bit activations run at 0.65x of cuBLAS FP16
  (0.60x at Nout = 6912). With 4-bit activations the gain is 1.13x, with 1–2-bit activations 1.22x, with binary ±1
  weights and 1-bit activations 1.54x. All configurations stay below the INT8 wgmma peak of 9.71e14 MAC/s.
* **Why:**
  1. Ternary x 8-bit needs 2 x 8 = 16 one-bit products per MAC, while the 1-bit tensor core is only about 7.9x
     cheaper than INT8 per MAC. The bit-plane decomposition costs more than the precision reduction saves.
  2. Once activations drop to 1–2 bits, throughput stalls at about 5.2e14 MAC/s: the bottleneck becomes writing the
     dense M x Nout int32 output back to memory. Unlike similarity search, a linear layer's output cannot be
     reduced in the epilogue to a top-k or a short hit list, so the fused-epilogue advantage of the engine does not
     apply.
* Only the GEMM itself is measured (no activation quantisation, packing into bit planes, or the rest of a
  transformer block); packing is done on the CPU in this experiment.
* Synthetic uniformly random weights and activations; speed does not depend on the values, but no trained model was
  run.
