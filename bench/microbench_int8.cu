// Baseline 3 (peak only): INT8 tensor core via wgmma m64nNk32 s8.s8 (IGMMA). Same structure as microbench B.
// Bits expanded to bytes: one INT8 MAC does the work of exactly one bit-MAC, and the operand takes 8x the memory.
// This is an UPPER BOUND for an INT8-based engine (no global memory traffic, no epilogue).
// usage: microbench_int8 [out.csv]
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <cuda_runtime.h>
#include "../kernels/wgmma_b1_gen.h"
#define DEF(N, REGS, OPS)                                                                                              \
  __device__ __forceinline__ void igmma_n##N(int* d, uint64_t a, uint64_t b) {                                         \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k32.s32.s8.s8 {" REGS "}, %" #OPS ", %" #OPS "+1, 1;\n" :: ); }
// operand lists are long; generate with a helper macro instead
#define R4(a,b,c,d) "%" #a ",%" #b ",%" #c ",%" #d
#define D4(i) "+r"(d[i]), "+r"(d[i+1]), "+r"(d[i+2]), "+r"(d[i+3])
__device__ __forceinline__ void igmma_n64(int* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {" R4(0,1,2,3) "," R4(4,5,6,7) "," R4(8,9,10,11) "," R4(12,13,14,15) ","
               R4(16,17,18,19) "," R4(20,21,22,23) "," R4(24,25,26,27) "," R4(28,29,30,31) "}, %32, %33, 1;\n"
               : D4(0), D4(4), D4(8), D4(12), D4(16), D4(20), D4(24), D4(28) : "l"(a), "l"(b));
}
__device__ __forceinline__ void igmma_n128(int* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {" R4(0,1,2,3) "," R4(4,5,6,7) "," R4(8,9,10,11) "," R4(12,13,14,15) ","
               R4(16,17,18,19) "," R4(20,21,22,23) "," R4(24,25,26,27) "," R4(28,29,30,31) "," R4(32,33,34,35) "," R4(36,37,38,39) ","
               R4(40,41,42,43) "," R4(44,45,46,47) "," R4(48,49,50,51) "," R4(52,53,54,55) "," R4(56,57,58,59) "," R4(60,61,62,63) "}, %64, %65, 1;\n"
               : D4(0), D4(4), D4(8), D4(12), D4(16), D4(20), D4(24), D4(28), D4(32), D4(36), D4(40), D4(44), D4(48), D4(52), D4(56), D4(60) : "l"(a), "l"(b));
}
template <int N>
__global__ void bench(const uint8_t* img, long iters, int G, long* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  for (int i = threadIdx.x; i < 2048 + N * 32; i += blockDim.x) sm[i] = img[i] & 1;  // 0/1 bytes = expanded bits
  __syncthreads();
  uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  uint64_t dA = wgmma_desc(base, 128, 256), dB = wgmma_desc(base + 2048, 128, 256);
  int d[N / 2]; for (int i = 0; i < N / 2; i++) d[i] = 0;
  for (long it = 0; it < iters; it++) {
    wgmma_fence();
    for (int g = 0; g < G; g++) { if (N == 64) igmma_n64(d, dA, dB); else igmma_n128(d, dA, dB); }
    wgmma_commit(); wgmma_wait0();
  }
  long s = 0; for (int i = 0; i < N / 2; i++) s += d[i];
  if (blockIdx.x == 0) out[threadIdx.x] = s;
}
int main(int argc, char** argv) {
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); int sms = p.multiProcessorCount;
  std::vector<uint8_t> img(1 << 16); for (auto& x : img) x = rand();
  uint8_t* dimg; long* dout; cudaMalloc(&dimg, img.size()); cudaMemcpy(dimg, img.data(), img.size(), cudaMemcpyHostToDevice); cudaMalloc(&dout, 8 * 1024);
  FILE* csv = fopen(argc > 1 ? argv[1] : "/dev/null", "w"); fprintf(csv, "bench,N,G,wg_per_block,blocks_per_sm,seconds,int8_mac_per_s\n");
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); double best = 0;
  for (int N : {64, 128}) for (int G : {1, 4, 8}) for (int wg : {1, 2, 4}) for (int bps : {1, 2, 4}) {
    if (wg * bps > 8) continue;
    long iters = 4000000L / (N * G) * 8 / (wg * bps) + 100; double ms_best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
      cudaEventRecord(e0);
      if (N == 64) bench<64><<<sms * bps, 128 * wg, 2048 + N * 32>>>(dimg, iters, G, dout); else bench<128><<<sms * bps, 128 * wg, 2048 + N * 32>>>(dimg, iters, G, dout);
      cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); if (rep) ms_best = std::min(ms_best, (double)ms);
    }
    if (cudaGetLastError()) continue;
    double r = (double)iters * G * 64.0 * N * 32 * wg * sms * bps / (ms_best * 1e-3); best = std::max(best, r);
    printf("D_int8 N=%d G=%d wg/blk=%d blk/SM=%d : %.4e int8-MAC/s\n", N, G, wg, bps, r);
    fprintf(csv, "D_int8_wgmma,%d,%d,%d,%d,%.6f,%.6e\n", N, G, wg, bps, ms_best * 1e-3, r);
  }
  printf("BEST INT8 peak: %.4e MAC/s\n", best); fclose(csv);
}
