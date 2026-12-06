// Peak 1-bit throughput, no global-memory traffic in the timed loops.
//  A: mma.sync m16n8k256 b1 and.popc (BMMA)       B: wgmma m64nNk256 b1 and.popc (BGMMA)
//  C: CUDA-core popc(a&b), 32- and 64-bit words
// Unit: bit-MAC = one AND + one accumulate. TOPs convention used for literature comparison: 1 bit-MAC = 2 ops.
// usage: microbench [out.csv]      (the checked-in results/microbench.csv was produced this way)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "../kernels/wgmma_b1_gen.h"

// ---------------- B: wgmma ----------------
// mode 0: one accumulator set, commit+wait every G wgmmas.  (smem operands are static random data)
#define DEF_WGMMA(N)                                                                              \
  __global__ void bench_wgmma_n##N(const uint8_t* img, long iters, int G, long* out) {            \
    extern __shared__ __align__(128) uint8_t sm[];                                                \
    const int nb = 64 * 32 + N * 32;                                                              \
    for (int i = threadIdx.x; i < nb; i += blockDim.x) sm[i] = img[i];                            \
    __syncthreads();                                                                              \
    uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);                                       \
    uint64_t dA = wgmma_desc(base, 128, 256), dB = wgmma_desc(base + 64 * 32, 128, 256);          \
    int d[N / 2];                                                                                 \
    for (int i = 0; i < N / 2; i++) d[i] = 0;                                                     \
    for (long it = 0; it < iters; it++) {                                                         \
      wgmma_fence();                                                                              \
      for (int g = 0; g < G; g++) wgmma_b1_n##N(d, dA, dB);                                       \
      wgmma_commit();                                                                             \
      wgmma_wait0();                                                                              \
    }                                                                                             \
    long s = 0;                                                                                   \
    for (int i = 0; i < N / 2; i++) s += d[i];                                                    \
    if (blockIdx.x == 0) out[threadIdx.x] = s;                                                    \
  }
DEF_WGMMA(8) DEF_WGMMA(16) DEF_WGMMA(32) DEF_WGMMA(64) DEF_WGMMA(128) DEF_WGMMA(256)

// ---------------- A: mma.sync m16n8k256 ----------------
__device__ __forceinline__ void bmma(int* d, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// U independent accumulator sets per warp (U mma per loop iteration), operands in registers.
template <int U>
__global__ void bench_mma(const unsigned* img, long iters, long* out) {
  unsigned a[4], b[2];
  for (int i = 0; i < 4; i++) a[i] = img[threadIdx.x * 6 + i];
  for (int i = 0; i < 2; i++) b[i] = img[threadIdx.x * 6 + 4 + i];
  int d[U][4];
  for (int u = 0; u < U; u++) for (int i = 0; i < 4; i++) d[u][i] = 0;
  for (long it = 0; it < iters; it++)
    for (int u = 0; u < U; u++) bmma(d[u], a, b);
  long s = 0;
  for (int u = 0; u < U; u++) for (int i = 0; i < 4; i++) s += d[u][i];
  if (blockIdx.x == 0) out[threadIdx.x] = s;
}

// ---------------- C: CUDA core popc ----------------
// Each thread: R query words in registers, scans a W-word smem table (L1-resident "library" chunk):
// acc[r] += popc(q[r] & lib[w]).  This is the best case for CUDA cores (no global loads).
template <typename T, int R>
__global__ void bench_popc(const T* img, long iters, long* out) {
  extern __shared__ __align__(16) uint8_t smraw[];
  T* sm = (T*)smraw;
  const int W = 1024;
  for (int i = threadIdx.x; i < W; i += blockDim.x) sm[i] = img[i];
  __syncthreads();
  T q[R]; unsigned acc[R];
  for (int r = 0; r < R; r++) { q[r] = img[W + threadIdx.x * R + r]; acc[r] = 0; }
  for (long it = 0; it < iters; it++) {
#pragma unroll 8
    for (int w = 0; w < W; w++) {
      T l = sm[w];
#pragma unroll
      for (int r = 0; r < R; r++) acc[r] += (sizeof(T) == 8) ? __popcll(q[r] & l) : __popc((unsigned)(q[r] & l));
    }
  }
  long s = 0;
  for (int r = 0; r < R; r++) s += acc[r];
  if (blockIdx.x == 0) out[threadIdx.x] = s;
}

static double time_it(void (*launch)(long), long iters) {
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  launch(iters / 8 + 1); cudaDeviceSynchronize();
  double best = 1e30;
  for (int rep = 0; rep < 3; rep++) {
    cudaEventRecord(e0); launch(iters); cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
  }
  cudaError_t e = cudaGetLastError(); if (e) { printf("  (skipped: %s)\n", cudaGetErrorString(e)); return -1; }
  return best * 1e-3;
}
static uint8_t* dimg; static long* dout; static int g_blocks, g_threads, g_G;
#define LAUNCH_W(N) static void launch_w##N(long it) { bench_wgmma_n##N<<<g_blocks, g_threads, 64 * 32 + N * 32>>>(dimg, it, g_G, dout); }
LAUNCH_W(8) LAUNCH_W(16) LAUNCH_W(32) LAUNCH_W(64) LAUNCH_W(128) LAUNCH_W(256)
template <int U> static void launch_m(long it) { bench_mma<U><<<g_blocks, g_threads>>>((unsigned*)dimg, it, dout); }
template <typename T, int R> static void launch_p(long it) { bench_popc<T, R><<<g_blocks, g_threads, 1024 * sizeof(T)>>>((T*)dimg, it, dout); }

int main(int argc, char** argv) {
  FILE* csv = fopen(argc > 1 ? argv[1] : "/dev/null", "w");
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  int sms = p.multiProcessorCount;
  fprintf(csv, "# device=%s sms=%d\nbench,config,blocks_per_sm,threads_per_block,seconds,bit_mac_per_s,TOPs_per_s\n", p.name, sms);
  std::vector<uint8_t> img(1 << 20); srand(1); for (auto& x : img) x = rand();
  cudaMalloc(&dimg, img.size()); cudaMemcpy(dimg, img.data(), img.size(), cudaMemcpyHostToDevice);
  cudaMalloc(&dout, 8 * 2048);
  auto report = [&](const char* bench, const std::string& cfg, int bps, double sec, double macs) {
    if (sec < 0) return;
    double r = macs / sec;
    printf("%-10s %-28s blk/SM=%-2d thr=%-4d  %8.4f s  %10.4e bit-MAC/s  %9.1f TOPs/s\n", bench, cfg.c_str(), bps, g_threads, sec, r, 2 * r / 1e12);
    fprintf(csv, "%s,%s,%d,%d,%.6f,%.6e,%.2f\n", bench, cfg.c_str(), bps, g_threads, sec, r, 2 * r / 1e12); fflush(csv);
  };
  // B
  struct { int n; void (*f)(long); } W[] = {{8, launch_w8}, {16, launch_w16}, {32, launch_w32}, {64, launch_w64}, {128, launch_w128}, {256, launch_w256}};
  for (auto& w : W)
    for (int G : {1, 4})
      for (int wg : {1, 2, 4})
        for (int bps : {1, 2, 4}) {
          if (wg * bps > 8) continue;
          g_blocks = sms * bps; g_threads = 128 * wg; g_G = G;
          long iters = 40000000L / (w.n * G) / (wg * bps) + 100;
          double sec = time_it(w.f, iters);
          report("B_wgmma", "N=" + std::to_string(w.n) + " G=" + std::to_string(G) + " wg/blk=" + std::to_string(wg), bps, sec,
                 (double)iters * G * 64.0 * w.n * 256.0 * wg * g_blocks);
        }
  // A
  for (int bps : {1, 2, 4, 8, 16})
    for (int warps : {1, 4, 8}) {
      if (bps * warps > 64) continue;
      g_blocks = sms * bps; g_threads = 32 * warps;
      long iters = 200000000L / (bps * warps) + 100;
#define RUN_A(U) { double sec = time_it(launch_m<U>, iters / U); report("A_mma.sync", "U=" #U " warps/blk=" + std::to_string(warps), bps, sec, (double)(iters / U) * U * 16.0 * 8 * 256 * warps * g_blocks); }
      RUN_A(1) RUN_A(2) RUN_A(4) RUN_A(8)
    }
  // C
  for (int bps : {1, 2, 4})
    for (int thr : {256, 512, 1024}) {
      if ((long)bps * thr > 2048) continue;
      g_blocks = sms * bps; g_threads = thr;
      long iters = 20000;
#define RUN_C(T, R, bits) { double sec = time_it(launch_p<T, R>, iters / R); report("C_popc" #bits, "R=" #R, bps, sec, (double)(iters / R) * 1024.0 * R * bits * thr * g_blocks); }
      RUN_C(unsigned, 4, 32) RUN_C(unsigned, 8, 32) RUN_C(unsigned, 16, 32)
      RUN_C(unsigned long long, 4, 64) RUN_C(unsigned long long, 8, 64) RUN_C(unsigned long long, 16, 64)
    }
  fclose(csv);
  return 0;
}
