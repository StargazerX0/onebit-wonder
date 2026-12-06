// End-to-end engine throughput on synthetic random codes.
// usage: bench_engine M N K mode(none|top1|thresh|all) [W=4] [LGcap=32] [sort=1] [csv]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <omp.h>
#include "../kernels/bitcore.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static void gen(std::vector<uint8_t>& v, long n, size_t nb, uint64_t seed) {
  v.resize(n * nb);
#pragma omp parallel
  { uint64_t s = seed * 1000003 + omp_get_thread_num() * 7919 + 1;
#pragma omp for schedule(static)
    for (long i = 0; i < (long)(n * nb / 8); i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; memcpy(&v[i * 8], &s, 8); } }
}
int main(int argc, char** argv) {
  if (argc < 5) { printf("usage: %s M N K mode [W] [LGcap] [sort] [csv]\n", argv[0]); return 1; }
  long M = atol(argv[1]), N = atol(argv[2]); int K = atoi(argv[3]); std::string mode = argv[4];
  int W = argc > 5 ? atoi(argv[5]) : 4, cap = argc > 6 ? atoi(argv[6]) : 32, srt = argc > 7 ? atoi(argv[7]) : 1;
  const char* csv = argc > 8 ? argv[8] : nullptr; int pipe = getenv("BC_PIPE") ? atoi(getenv("BC_PIPE")) : 0;
  size_t nb = (K + 7) / 8; int kc = bc::kc_of(K);
  std::vector<uint8_t> Q, L, Qt, Lt; gen(Q, M, nb, 1); gen(L, N, nb, 2);
  std::vector<uint16_t> lp(N);
#pragma omp parallel for
  for (long l = 0; l < N; l++) lp[l] = bc::popcnt_bytes(&L[l * nb], nb);
  if (srt) {  // sort library by popcount so that per-tile bmin is tight
    std::vector<uint32_t> perm(N); std::iota(perm.begin(), perm.end(), 0u);
    std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) { return lp[a] < lp[b]; });
    std::vector<uint8_t> L2(L.size());
#pragma omp parallel for
    for (long l = 0; l < N; l++) memcpy(&L2[l * nb], &L[(size_t)perm[l] * nb], nb);
    L.swap(L2);
  }
  bc::pack_tiles(Q.data(), M, nb, nb, kc, 64, Qt); bc::pack_tiles(L.data(), N, nb, nb, kc, 128, Lt);
  int nQT = (M + 63) / 64, nLT = (N + 127) / 128;
  std::vector<uint16_t> lpop((size_t)nLT * 128, 0xFFFF); std::vector<int> bmin(nLT, 1 << 20), ra((size_t)nQT * 64, 1 << 30);
  for (long l = 0; l < N; l++) { lpop[l] = bc::popcnt_bytes(&L[l * nb], nb); bmin[l / 128] = std::min(bmin[l / 128], (int)lpop[l]); }
  for (long q = 0; q < M; q++) ra[q] = 7 * bc::popcnt_bytes(&Q[q * nb], nb);  // threshold predicate 10c >= 7(|q|+|l|): never true, so this times the epilogue fast path (no hits on random data either way)
  BcParams p{}; p.lib = up(Lt); p.qry = up(Qt); p.libPop = up(lpop); p.tileBmin = up(bmin); p.qRa = up(ra);
  p.nLib = N; p.nQ = M; p.nLibTiles = nLT; p.nQTiles = nQT; p.kc = kc; p.LG = bc::pick_LG(kc, W, cap); p.alpha = 10; p.beta = 7;
  std::vector<unsigned long long> best(M, 0), cnt(1, 0); std::vector<BcHit> out(1 << 20);
  p.best = up(best); p.outCount = up(cnt); p.out = up(out); p.outCap = out.size();
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  double pairs = (double)nQT * 64 * (double)nLT * 128;  // pairs actually computed (incl. padding)
  for (std::string m : {"none", "top1", "thresh"}) {
    if (mode != "all" && mode != m) continue;
    double bestms = 1e30;
    for (int rep = 0; rep < 4; rep++) {
      CK(cudaMemset(p.best, 0, M * 8)); CK(cudaMemset(p.outCount, 0, 8)); CK(cudaDeviceSynchronize());
      cudaEventRecord(e0);
      if (m == "none") CK(bc_launch<BC_NONE>(p, W)); else if (m == "top1") CK((pipe ? bc_launch<BC_TOP1, true>(p, W) : bc_launch<BC_TOP1, false>(p, W)));
      else CK((pipe ? bc_launch<BC_THRESH, true>(p, W) : bc_launch<BC_THRESH, false>(p, W)));
      cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1);
      if (rep > 0) bestms = std::min(bestms, (double)ms);
    }
    double sec = bestms * 1e-3, pps = pairs / sec, mac = pps * kc * 256;
    double hbm = ((double)nLT * kc * 4096 + (double)((nLT + p.LG - 1) / p.LG) * nQT * kc * 2048) / sec;  // bytes pulled through TMA / s
    printf("%-6s M=%ld N=%ld K=%d W=%d LG=%d sort=%d : %9.3f ms  %.3e pairs/s  %.3e bit-MAC/s (%.1f%% of 7.69e15 peak)  TMA %.1f GB/s\n",
           m.c_str(), M, N, K, W, p.LG, srt, bestms, pps, mac, 100 * mac / 7.69e15, hbm / 1e9);
    if (csv) { FILE* f = fopen(csv, "a"); fprintf(f, "%s,%ld,%ld,%d,%d,%d,%d,%.4f,%.4e,%.4e,%.2f\n", m.c_str(), M, N, K, W, p.LG, srt, bestms, pps, mac, hbm / 1e9); fclose(f); }
  }
  return 0;
}
