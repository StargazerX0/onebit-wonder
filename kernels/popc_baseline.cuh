// Baseline 2: the same exact search on CUDA cores only (64-bit popc), same H100, same data layout, same fused epilogue idea.
// CTA: LT library tiles resident in smem (TMA bulk copy, same BGMMA-order tiles as the tensor-core engine); every thread
// owns one query in registers (KC*4 u64 words) and scans the resident vectors:
//   top-1:   Hamming = popc(q XOR l) directly (XOR is free on CUDA cores, no |l| bias needed), min-reduction in registers
//   thresh:  c = popc(q AND l), test c*alpha >= beta*(|q|+|l|) - gamma
// This mirrors microbenchmark C (query words in registers, library in smem), which is the best case for CUDA cores.
#pragma once
#include "bitcore.cuh"
struct PbParams {
  const uint8_t* lib; const uint64_t* qnat;   // qnat: natural layout, KC*4 u64 per query
  const uint16_t* libPop; const int* qRa;
  unsigned long long* best;                   // top-1: min over l of (Hamming<<32 | l)
  unsigned long long* outCount;               // thresh: number of hits (count only)
  long nLib, nQ; int nLibTiles, LT, alpha, beta;
};
template <int KC, int MODE>
__global__ void __launch_bounds__(1024, 2) pb_kernel(PbParams p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x;
  const uint32_t tileBytes = KC * 4096;
  const int t0 = blockIdx.x * p.LT, nT = min(p.LT, p.nLibTiles - t0);
  const uint32_t smLib = (uint32_t)__cvta_generic_to_shared(sm), smBar = smLib + p.LT * tileBytes;
  uint16_t* smPop = (uint16_t*)(sm + p.LT * tileBytes + 16);
  if (tid == 0) bc_mbar_init(smBar);
  __syncthreads();
  if (tid == 0) bc_tma_load(smLib, p.lib + (size_t)t0 * tileBytes, nT * tileBytes, smBar);
  if (MODE == BC_THRESH) for (int i = tid; i < nT * 128; i += blockDim.x) smPop[i] = p.libPop[(long)t0 * 128 + i];
  bc_mbar_wait(smBar, 0);
  __syncthreads();
  const long lb = (long)t0 * 128;
  const int nV = (int)min((long)nT * 128, p.nLib - lb);
  unsigned long long hits = 0;
  for (long q = tid; q < p.nQ; q += blockDim.x) {
    uint64_t w[KC * 4];
#pragma unroll
    for (int i = 0; i < KC * 4; i++) w[i] = p.qnat[q * (KC * 4) + i];
    unsigned long long bestk = ~0ull;
    const int ra = (MODE == BC_THRESH) ? p.qRa[q] : 0;
    for (int v = 0; v < nV; v++) {
      const uint64_t* base = (const uint64_t*)(sm + (size_t)(v >> 7) * tileBytes + ((v & 127) >> 3) * 256 + (v & 7) * 16);
      int s = 0;
#pragma unroll
      for (int i = 0; i < KC * 2; i++) {  // 16-byte piece i: chunk i/2, half i%2
        const uint64_t* pc = (const uint64_t*)((const uint8_t*)base + (i >> 1) * 4096 + (i & 1) * 128);
        if (MODE == BC_TOP1) s += __popcll(w[2 * i] ^ pc[0]) + __popcll(w[2 * i + 1] ^ pc[1]);
        else s += __popcll(w[2 * i] & pc[0]) + __popcll(w[2 * i + 1] & pc[1]);
      }
      if (MODE == BC_TOP1) bestk = min(bestk, ((unsigned long long)(uint32_t)s << 32) | (uint32_t)(lb + v));
      else hits += ((long)s * p.alpha >= (long)ra + (long)p.beta * smPop[v]);
    }
    if (MODE == BC_TOP1 && bestk < p.best[q]) atomicMin(&p.best[q], bestk);
  }
  if (MODE == BC_THRESH && hits) atomicAdd(p.outCount, hits);
}
template <int KC, int MODE>
inline cudaError_t pb_launch(const PbParams& p, cudaStream_t stream = 0) {
  size_t smem = (size_t)p.LT * KC * 4096 + 16 + (size_t)p.LT * 128 * 2 + 16;
  cudaFuncSetAttribute(pb_kernel<KC, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  pb_kernel<KC, MODE><<<(p.nLibTiles + p.LT - 1) / p.LT, 1024, smem, stream>>>(p);
  return cudaGetLastError();
}
