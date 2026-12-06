// HBM read bandwidth of this GPU: sum a large u64 array (16 GB) with plain coalesced loads.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void sumk(const unsigned long long* a, size_t n, unsigned long long* out) {
  unsigned long long s = 0; size_t i0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = i0; i < n; i += stride) s += a[i];
  if (s == 0x123456789) out[0] = s;
}
int main() {
  size_t n = (size_t)2 << 30; unsigned long long *a, *o; cudaMalloc(&a, n * 8); cudaMalloc(&o, 8); cudaMemset(a, 1, n * 8);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); double best = 0;
  for (int blocks : {132 * 8, 132 * 32, 132 * 128}) for (int thr : {256, 1024}) for (int rep = 0; rep < 3; rep++) {
    cudaEventRecord(e0); sumk<<<blocks, thr>>>(a, n, o); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1);
    double bw = n * 8.0 / (ms * 1e-3) / 1e9; if (bw > best) best = bw;
  }
  printf("HBM read bandwidth (best): %.1f GB/s\n", best);
}
