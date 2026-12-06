// One BGMMA (m64nNk256) vs CPU, element-exact, for N in {8..256}.
// Establishes: smem layout (core matrix = 8 vectors x 16 bytes, LSB-first bits; LBO = K-half pitch, SBO = 8-vector group pitch)
// and the accumulator fragment layout: reg i of (warp w, lane l): row = 16w + l/4 + 8*((i>>1)&1), col = 8*(i>>2) + 2*(l%4) + (i&1).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "../kernels/wgmma_b1_gen.h"
#define DEF(N)                                                                                  \
  __global__ void k##N(const uint8_t* img, int* out) {                                          \
    extern __shared__ __align__(128) uint8_t sm[];                                              \
    for (int i = threadIdx.x; i < 2048 + N * 32; i += blockDim.x) sm[i] = img[i];               \
    __syncthreads();                                                                            \
    uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);                                     \
    int d[N / 2];                                                                               \
    wgmma_fence();                                                                              \
    wgmma_b1_n##N##_init(d, wgmma_desc(base, 128, 256), wgmma_desc(base + 2048, 128, 256));     \
    wgmma_commit(); wgmma_wait0();                                                              \
    int w = threadIdx.x / 32, l = threadIdx.x % 32;                                             \
    for (int i = 0; i < N / 2; i++) {                                                           \
      int row = 16 * w + l / 4 + 8 * ((i >> 1) & 1), col = 8 * (i >> 2) + 2 * (l % 4) + (i & 1); \
      out[row * N + col] = d[i];                                                                \
    }                                                                                           \
  }
DEF(8) DEF(16) DEF(32) DEF(64) DEF(128) DEF(256)
// vector v (row of A or column of B), 256 bits = 32 bytes, stored in BGMMA order
static void put(uint8_t* region, int v, const uint8_t* bits32) {
  for (int h = 0; h < 2; h++) memcpy(region + (v / 8) * 256 + h * 128 + (v % 8) * 16, bits32 + h * 16, 16);
}
int main() {
  uint8_t* dimg; int* dout; cudaMalloc(&dimg, 2048 + 256 * 32); cudaMalloc(&dout, 64 * 256 * 4);
  int fails = 0;
  for (int N : {8, 16, 32, 64, 128, 256})
    for (int pat = 0; pat < 4; pat++) {  // 0 random, 1 all zero, 2 all one, 3 sparse random
      std::vector<uint8_t> A(64 * 32), B(N * 32), img(2048 + N * 32, 0);
      srand(N * 7 + pat);
      for (auto& x : A) x = pat == 0 ? rand() : pat == 1 ? 0 : pat == 2 ? 0xFF : (rand() & rand() & rand());
      for (auto& x : B) x = pat == 0 ? rand() : pat == 1 ? 0 : pat == 2 ? 0xFF : (rand() & rand());
      for (int r = 0; r < 64; r++) put(img.data(), r, &A[r * 32]);
      for (int c = 0; c < N; c++) put(img.data() + 2048, c, &B[c * 32]);
      cudaMemcpy(dimg, img.data(), img.size(), cudaMemcpyHostToDevice);
      switch (N) { case 8: k8<<<1,128,img.size()>>>(dimg,dout); break; case 16: k16<<<1,128,img.size()>>>(dimg,dout); break;
        case 32: k32<<<1,128,img.size()>>>(dimg,dout); break; case 64: k64<<<1,128,img.size()>>>(dimg,dout); break;
        case 128: k128<<<1,128,img.size()>>>(dimg,dout); break; case 256: k256<<<1,128,img.size()>>>(dimg,dout); break; }
      std::vector<int> o(64 * N); cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost);
      int bad = 0;
      for (int r = 0; r < 64; r++) for (int c = 0; c < N; c++) {
        int ref = 0; for (int b = 0; b < 32; b++) ref += __builtin_popcount(A[r * 32 + b] & B[c * 32 + b]);
        if (ref != o[r * N + c]) bad++;
      }
      printf("N=%3d pattern=%d : %s (%d mismatches of %d)\n", N, pat, bad ? "FAIL" : "ok", bad, 64 * N);
      fails += bad != 0;
    }
  printf(fails ? "LAYOUT TEST FAILED\n" : "LAYOUT TEST PASSED\n");
  return fails != 0;
}
