// Experiment: a BitNet-style linear layer on the 1-bit tensor core.
//   y[m][j] = sum_k W[j][k] * x[m][k],   W ternary {-1,0,+1} (or binary +-1),  x = B-bit integers (signed two's complement
//   for B > 1, {0,1} for B = 1).
// Mapping to AND+popcount:  W = Wp - Wn (two bit masks), x = sum_b s_b 2^b x_b (bit planes; s_b = -1 for the sign plane)
//   y = sum_b s_b 2^b ( popc(x_b AND Wp_j) - popc(x_b AND Wn_j) )
// Wp_j / Wn_j are stored as adjacent library columns (2j, 2j+1): both land in the same thread's accumulators (d[i], d[i+1]),
// so the subtraction and the 2^b weighting are fused in registers; only the final M x Nout int32 result is written.
// Cost: 2*B bit-GEMM elements per ternary MAC (B for binary +-1 weights, mode=binary: y = 2*popc(x AND Wp) - popc(x)).
// usage: bitlinear M Nout Kin B [mode=ternary|binary] [reps=5] [check=1] [gpu=0] [csv=...]
// Baselines measured in the same run: cuBLAS FP16 GEMM (tensor cores) and FP32 SGEMM, same shapes.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <chrono>
#include <algorithm>
#include <omp.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include "../../kernels/bitcore.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }

struct BlParams {
  const uint8_t* lib;   // weight tiles: 128 columns each (= 64 outputs: Wp_j, Wn_j interleaved; binary mode: 128 outputs)
  const uint8_t* qry;   // activation tiles: tile index = tokenTile * B + plane, 64 tokens each
  const int* xpop;      // binary mode: popcount of each plane row (nTokTiles*B*64)
  int* y;               // M x Nout
  int M, Nout, nLibTiles, nTokTiles, kc, B, qSplit, binary, signedAct;
};
__global__ void __launch_bounds__(128, 1) bl_kernel(BlParams p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t libTileBytes = p.kc * 4096, qTileBytes = p.kc * 2048;
  const int t0 = blockIdx.x / p.qSplit, part = blockIdx.x % p.qSplit;
  const int ttBeg = (int)((long)p.nTokTiles * part / p.qSplit), ttEnd = (int)((long)p.nTokTiles * (part + 1) / p.qSplit);
  const uint32_t smLib = (uint32_t)__cvta_generic_to_shared(sm), smQ = smLib + libTileBytes, smBar = smQ + 2 * qTileBytes;
  if (tid == 0) { bc_mbar_init(smBar); bc_mbar_init(smBar + 8); bc_mbar_init(smBar + 16); }
  __syncthreads();
  const int jBeg = ttBeg * p.B, jEnd = ttEnd * p.B;
  if (tid == 0) { bc_tma_load(smLib, p.lib + (size_t)t0 * libTileBytes, libTileBytes, smBar); if (jEnd > jBeg) bc_tma_load(smQ, p.qry + (size_t)jBeg * qTileBytes, qTileBytes, smBar + 8); }
  bc_mbar_wait(smBar, 0);
  int d[64], S[64];
  for (int j = jBeg; j < jEnd; j++) {
    const int jj = j - jBeg, buf = jj & 1, tt = j / p.B, b = j % p.B;
    if (tid == 0 && j + 1 < jEnd) bc_tma_load(smQ + (buf ^ 1) * qTileBytes, p.qry + (size_t)(j + 1) * qTileBytes, qTileBytes, smBar + 8 + 8 * (buf ^ 1));
    bc_mbar_wait(smBar + 8 + 8 * buf, (jj >> 1) & 1);
    const uint32_t qAddr = smQ + buf * qTileBytes;
    wgmma_fence();
    wgmma_b1_n128_init(d, wgmma_desc(qAddr, 128, 256), wgmma_desc(smLib, 128, 256));
    for (int q = 1; q < p.kc; q++) wgmma_b1_n128(d, wgmma_desc(qAddr + q * 2048, 128, 256), wgmma_desc(smLib + q * 4096, 128, 256));
    wgmma_commit(); wgmma_wait0();
    const int w = (p.signedAct && b == p.B - 1 && p.B > 1) ? -(1 << b) : (1 << b);
    const int r0 = tt * 64 + 16 * warp + (lane >> 2), r1 = r0 + 8;
    if (!p.binary) {  // ternary: S[i/2] accumulates (Wp - Wn) contributions; d[i], d[i+1] are columns 2j, 2j+1
#pragma unroll
      for (int i = 0; i < 64; i += 2) { const int v = (d[i] - d[i + 1]) * w; S[i >> 1] = b == 0 ? v : S[i >> 1] + v; }
    } else {          // binary +-1: y = 2*popc(x AND Wp) - popc(x)
      const int px0 = p.xpop[(size_t)j * 64 + 16 * warp + (lane >> 2)], px1 = p.xpop[(size_t)j * 64 + 16 * warp + (lane >> 2) + 8];
#pragma unroll
      for (int i = 0; i < 64; i++) { const int v = (2 * d[i] - ((i >> 1) & 1 ? px1 : px0)) * w; S[i] = b == 0 ? v : S[i] + v; }
    }
    if (b == p.B - 1) {
      if (!p.binary) {
#pragma unroll
        for (int i = 0; i < 64; i += 2) {
          const int row = (i >> 1) & 1 ? r1 : r0; const int o = t0 * 64 + 4 * (i >> 2) + (lane & 3);
          if (row < p.M && o < p.Nout) p.y[(size_t)row * p.Nout + o] = S[i >> 1];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 64; i++) {
          const int row = (i >> 1) & 1 ? r1 : r0; const int o = t0 * 128 + 8 * (i >> 2) + 2 * (lane & 3) + (i & 1);
          if (row < p.M && o < p.Nout) p.y[(size_t)row * p.Nout + o] = S[i];
        }
      }
    }
    __syncthreads();
  }
}

int main(int argc, char** argv) {
  if (argc < 5) { printf("usage: %s M Nout Kin B [mode=ternary|binary] [reps=5] [check=1] [gpu=0] [csv=file]\n", argv[0]); return 1; }
  const int M = atoi(argv[1]), Nout = atoi(argv[2]), Kin = atoi(argv[3]), B = atoi(argv[4]);
  std::map<std::string, std::string> A; for (int i = 5; i < argc; i++) { std::string s = argv[i]; size_t e = s.find('='); if (e != std::string::npos) A[s.substr(0, e)] = s.substr(e + 1); }
  auto arg = [&](const char* k, const char* d) { return A.count(k) ? A[k] : std::string(d); };
  const bool binary = arg("mode", "ternary") == "binary"; const int reps = atoi(arg("reps", "5").c_str()); const bool check = atoi(arg("check", "1").c_str());
  CK(cudaSetDevice(atoi(arg("gpu", "0").c_str())));
  const int kc = bc::kc_of(Kin); const size_t nb = (size_t)kc * 32;
  // ---- random weights / activations
  std::vector<int8_t> W((size_t)Nout * Kin), X((size_t)M * Kin);
#pragma omp parallel
  { uint64_t s = 88172645463325252ull + omp_get_thread_num() * 7919;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
#pragma omp for schedule(static)
    for (long i = 0; i < (long)W.size(); i++) { uint64_t r = rnd() % 3; W[i] = binary ? ((r & 1) ? 1 : -1) : (int8_t)((int)r - 1); }
#pragma omp for schedule(static)
    for (long i = 0; i < (long)X.size(); i++) { int v = (int)(rnd() & ((1u << B) - 1)); if (B > 1 && v >= (1 << (B - 1))) v -= 1 << B; X[i] = (int8_t)v; } }
  // ---- pack: weights -> library columns; activations -> bit-plane query tiles
  const int nCols = binary ? Nout : 2 * Nout; std::vector<uint8_t> wb((size_t)nCols * nb, 0);
#pragma omp parallel for schedule(static)
  for (int j = 0; j < Nout; j++) for (int k = 0; k < Kin; k++) { int w = W[(size_t)j * Kin + k];
    if (binary) { if (w > 0) wb[(size_t)j * nb + (k >> 3)] |= 1 << (k & 7); }
    else { if (w > 0) wb[(size_t)(2 * j) * nb + (k >> 3)] |= 1 << (k & 7); if (w < 0) wb[(size_t)(2 * j + 1) * nb + (k >> 3)] |= 1 << (k & 7); } }
  std::vector<uint8_t> Lt; bc::pack_tiles(wb.data(), nCols, nb, nb, kc, 128, Lt); const int nLT = (nCols + 127) / 128;
  const int nTT = (M + 63) / 64; std::vector<uint8_t> xb((size_t)nTT * B * 64 * nb, 0); std::vector<int> xpop((size_t)nTT * B * 64, 0);
#pragma omp parallel for schedule(static)
  for (int m = 0; m < M; m++) for (int b = 0; b < B; b++) { size_t row = ((size_t)(m / 64) * B + b) * 64 + (m % 64); int pc = 0;
    for (int k = 0; k < Kin; k++) if ((X[(size_t)m * Kin + k] >> b) & 1) { xb[row * nb + (k >> 3)] |= 1 << (k & 7); pc++; } xpop[row] = pc; }
  std::vector<uint8_t> Qt; bc::pack_tiles(xb.data(), (long)nTT * B * 64, nb, nb, kc, 64, Qt);
  BlParams p{}; p.lib = up(Lt); p.qry = up(Qt); p.xpop = up(xpop); CK(cudaMalloc(&p.y, (size_t)M * Nout * 4)); CK(cudaMemset(p.y, 0x55, (size_t)M * Nout * 4));
  p.M = M; p.Nout = Nout; p.nLibTiles = nLT; p.nTokTiles = nTT; p.kc = kc; p.B = B; p.binary = binary; p.signedAct = 1;
  p.qSplit = std::max(1, std::min(nTT, (int)(1056 / std::max(1, nLT)) ));  // ~8 CTAs per SM queued
  if (A.count("qsplit")) p.qSplit = atoi(A["qsplit"].c_str());
  const size_t smem = (size_t)kc * 4096 + 2 * (size_t)kc * 2048 + 64;
  CK(cudaFuncSetAttribute(bl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  double best = 1e30;
  for (int r = 0; r <= reps; r++) { CK(cudaDeviceSynchronize()); double t = now(); bl_kernel<<<nLT * p.qSplit, 128, smem>>>(p); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); if (r) best = std::min(best, now() - t); }
  const double mac = (double)M * Nout * Kin;
  printf("bitlinear %s W, %d-bit act: M=%d Nout=%d Kin=%d  qSplit=%d  %.3f ms  %.3e MAC/s  (= %.3e bit-MAC/s on the tensor core, %d bit-GEMM elements per MAC)\n",
         binary ? "binary" : "ternary", B, M, Nout, Kin, p.qSplit, best * 1e3, mac / best, mac / best * (binary ? B : 2 * B), binary ? B : 2 * B);
  bool ok = true;
  if (check) {  // element-exact against an integer CPU reference (all rows if small, else a sample of rows)
    std::vector<int> y((size_t)M * Nout); CK(cudaMemcpy(y.data(), p.y, y.size() * 4, cudaMemcpyDeviceToHost));
    const int step = std::max(1, M / 256); long bad = 0, n = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : bad, n)
    for (int m = 0; m < M; m += step) for (int j = 0; j < Nout; j++) { int s = 0; for (int k = 0; k < Kin; k++) s += (int)W[(size_t)j * Kin + k] * (int)X[(size_t)m * Kin + k]; n++; if (s != y[(size_t)m * Nout + j]) bad++; }
    ok = bad == 0; printf("  check vs CPU integer reference: %ld outputs compared, %ld mismatches -> %s\n", n, bad, ok ? "EXACT" : "FAIL");
  }
  // ---- cuBLAS baselines: FP16 (tensor cores) and FP32, y = X * W^T
  double tH = 0, tS = 0;
  { cublasHandle_t h; cublasCreate(&h);
    std::vector<__half> hw(W.size()), hx(X.size()); for (size_t i = 0; i < W.size(); i++) hw[i] = __float2half((float)W[i]); for (size_t i = 0; i < X.size(); i++) hx[i] = __float2half((float)X[i]);
    __half *dW = up(hw), *dX = up(hx), *dY; CK(cudaMalloc(&dY, (size_t)M * Nout * 2)); __half one = __float2half(1.f), zero = __float2half(0.f);
    // column-major view: X^T is Kin x M, W^T is Kin x Nout;  Y^T (Nout x M) = W (Nout x Kin) * X^T  ==  op(A)=W^T^T
    double b2 = 1e30; for (int r = 0; r <= reps; r++) { CK(cudaDeviceSynchronize()); double t = now();
      cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, Nout, M, Kin, &one, dW, CUDA_R_16F, Kin, dX, CUDA_R_16F, Kin, &zero, dY, CUDA_R_16F, Nout, CUDA_R_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      CK(cudaDeviceSynchronize()); if (r) b2 = std::min(b2, now() - t); }
    tH = b2; cudaFree(dW); cudaFree(dX); cudaFree(dY);
    std::vector<float> fw(W.begin(), W.end()), fx(X.begin(), X.end()); float *sW = up(fw), *sX = up(fx), *sY; CK(cudaMalloc(&sY, (size_t)M * Nout * 4)); float o1 = 1, z0 = 0;
    b2 = 1e30; for (int r = 0; r <= std::min(reps, 2); r++) { CK(cudaDeviceSynchronize()); double t = now();
      cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, Nout, M, Kin, &o1, sW, Kin, sX, Kin, &z0, sY, Nout); CK(cudaDeviceSynchronize()); if (r) b2 = std::min(b2, now() - t); }
    tS = b2; cublasDestroy(h); }
  printf("  cuBLAS FP16 GEMM (tensor core): %.3f ms  %.3e MAC/s   |  cuBLAS SGEMM FP32: %.3f ms  %.3e MAC/s\n", tH * 1e3, mac / tH, tS * 1e3, mac / tS);
  printf("  1-bit path vs FP16 cuBLAS: %.2fx   vs INT8 wgmma peak (9.71e14 MAC/s, register-only microbenchmark, upper bound): %.2fx\n", tH / best, (mac / best) / 9.71e14);
  if (A.count("csv")) { FILE* f = fopen(A["csv"].c_str(), "a"); fprintf(f, "%s,%d,%d,%d,%d,%.4f,%.4e,%.4f,%.4e,%.4f,%.4e,%d\n", binary ? "binary" : "ternary", B, M, Nout, Kin, best * 1e3, mac / best, tH * 1e3, mac / tH, tS * 1e3, mac / tS, ok ? 1 : 0); fclose(f); }
  return ok ? 0 : 1;
}
