// CUDA-core baseline throughput + cross-check against the tensor-core engine (results must be identical).
// usage: bench_popc_baseline M N K [LT=2] [csv]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <omp.h>
#include "../kernels/popc_baseline.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static void gen(std::vector<uint8_t>& v, long n, size_t nb, uint64_t seed) {
  v.resize(n * nb);
#pragma omp parallel
  { uint64_t s = seed * 1000003 + omp_get_thread_num() * 7919 + 1;
#pragma omp for schedule(static)
    for (long i = 0; i < (long)(n * nb / 8); i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; memcpy(&v[i * 8], &s, 8); } }
}
template <int KC> void run(long M, long N, int LT, const char* csv) {
  int K = KC * 256; size_t nb = K / 8;
  std::vector<uint8_t> Q, L, Qt, Lt; gen(Q, M, nb, 1); gen(L, N, nb, 2);
  std::vector<uint16_t> lp(N);
#pragma omp parallel for
  for (long l = 0; l < N; l++) lp[l] = bc::popcnt_bytes(&L[l * nb], nb);
  { std::vector<uint32_t> perm(N); std::iota(perm.begin(), perm.end(), 0u);
    std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) { return lp[a] < lp[b]; });
    std::vector<uint8_t> L2(L.size());
#pragma omp parallel for
    for (long l = 0; l < N; l++) memcpy(&L2[l * nb], &L[(size_t)perm[l] * nb], nb);
    L.swap(L2); }
  bc::pack_tiles(Q.data(), M, nb, nb, KC, 64, Qt); bc::pack_tiles(L.data(), N, nb, nb, KC, 128, Lt);
  int nQT = (M + 63) / 64, nLT = (N + 127) / 128;
  std::vector<uint16_t> lpop((size_t)nLT * 128, 0xFFFF); std::vector<int> bmin(nLT, 1 << 20), ra((size_t)nQT * 64, 1 << 30), qpop(M);
  for (long l = 0; l < N; l++) { lpop[l] = bc::popcnt_bytes(&L[l * nb], nb); bmin[l / 128] = std::min(bmin[l / 128], (int)lpop[l]); }
  for (long q = 0; q < M; q++) { qpop[q] = bc::popcnt_bytes(&Q[q * nb], nb); ra[q] = 7 * qpop[q]; }
  std::vector<uint64_t> qn(M * KC * 4); memcpy(qn.data(), Q.data(), Q.size());
  // tensor-core engine (reference result)
  BcParams p{}; p.lib = up(Lt); p.qry = up(Qt); p.libPop = up(lpop); p.tileBmin = up(bmin); p.qRa = up(ra);
  p.nLib = N; p.nQ = M; p.nLibTiles = nLT; p.nQTiles = nQT; p.kc = KC; p.LG = bc::pick_LG(KC, 1, 2); p.alpha = 10; p.beta = 7;
  std::vector<unsigned long long> best(M, 0), cnt(1, 0), pbest(M, ~0ull); std::vector<BcHit> out(1 << 20);
  p.best = up(best); p.outCount = up(cnt); p.out = up(out); p.outCap = out.size();
  PbParams b{}; b.lib = p.lib; b.qnat = up(qn); b.libPop = p.libPop; b.qRa = p.qRa; b.best = up(pbest); b.outCount = up(cnt);
  b.nLib = N; b.nQ = M; b.nLibTiles = nLT; b.LT = LT; b.alpha = 10; b.beta = 7;
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  double pairs = (double)M * N; float ms; double t[4] = {1e30, 1e30, 1e30, 1e30};
  for (int rep = 0; rep < 3; rep++) {
    CK(cudaMemset(p.best, 0, M * 8)); CK(cudaMemset(p.outCount, 0, 8)); CK(cudaMemset(b.best, 0xFF, M * 8)); CK(cudaMemset(b.outCount, 0, 8)); CK(cudaDeviceSynchronize());
    cudaEventRecord(e0); CK(bc_launch<BC_TOP1>(p, 1)); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&ms, e0, e1); t[0] = std::min(t[0], (double)ms);
    cudaEventRecord(e0); CK(bc_launch<BC_THRESH>(p, 1)); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&ms, e0, e1); t[1] = std::min(t[1], (double)ms);
    cudaEventRecord(e0); CK((pb_launch<KC, BC_TOP1>(b))); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&ms, e0, e1); t[2] = std::min(t[2], (double)ms);
    cudaEventRecord(e0); CK((pb_launch<KC, BC_THRESH>(b))); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&ms, e0, e1); t[3] = std::min(t[3], (double)ms);
  }
  CK(cudaMemcpy(best.data(), p.best, M * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(pbest.data(), b.best, M * 8, cudaMemcpyDeviceToHost));
  unsigned long long c1, c2; CK(cudaMemcpy(&c1, p.outCount, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&c2, b.outCount, 8, cudaMemcpyDeviceToHost));
  long bad = 0;
  for (long q = 0; q < M; q++) { long gi = 0xFFFFFFFFu - (uint32_t)best[q]; int gh = qpop[q] - ((int)(best[q] >> 32) - BC_KEY_BIAS);
    bad += (gi != (long)(uint32_t)pbest[q] || gh != (int)(pbest[q] >> 32)); }
  printf("K=%d M=%ld N=%ld | tensor top1 %.3f ms (%.3e pairs/s) thresh %.3f ms (%.3e) | CUDA-core top1 %.3f ms (%.3e pairs/s) thresh %.3f ms (%.3e) | speedup top1 %.1fx thresh %.1fx | top1 mismatches %ld, thresh counts %llu vs %llu %s\n",
         K, M, N, t[0], pairs / t[0] * 1e3, t[1], pairs / t[1] * 1e3, t[2], pairs / t[2] * 1e3, t[3], pairs / t[3] * 1e3, t[2] / t[0], t[3] / t[1], bad, c1, c2, (bad || c1 != c2) ? "MISMATCH" : "identical");
  if (csv) { FILE* f = fopen(csv, "a");
    fprintf(f, "bgmma,top1,%ld,%ld,%d,%.4f,%.4e\nbgmma,thresh,%ld,%ld,%d,%.4f,%.4e\ncuda_core_popc64,top1,%ld,%ld,%d,%.4f,%.4e\ncuda_core_popc64,thresh,%ld,%ld,%d,%.4f,%.4e\n",
            M, N, K, t[0], pairs / t[0] * 1e3, M, N, K, t[1], pairs / t[1] * 1e3, M, N, K, t[2], pairs / t[2] * 1e3, M, N, K, t[3], pairs / t[3] * 1e3); fclose(f); }
}
int main(int argc, char** argv) {
  long M = atol(argv[1]), N = atol(argv[2]); int K = atoi(argv[3]); int LT = argc > 4 ? atoi(argv[4]) : 2; const char* csv = argc > 5 ? argv[5] : nullptr;
  if (K == 256) run<1>(M, N, LT, csv); else if (K == 512) run<2>(M, N, LT, csv); else if (K == 1024) run<4>(M, N, LT, csv); else if (K == 2048) run<8>(M, N, LT, csv); else printf("K must be 256/512/1024/2048\n");
}
