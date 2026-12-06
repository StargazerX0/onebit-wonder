// Correctness gate for exact top-k: engine result == CPU full sort by (Hamming, index), for every query and rank.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "../kernels/bitcore_topk.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static uint64_t rng = 88172645463325252ull;
static inline uint64_t xr() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static int total_fail = 0;
static void run_case(long M, long N, int K, int k, int pat) {
  size_t nb = (K + 7) / 8; int kc = bc::kc_of(K);
  std::vector<uint8_t> Q(M * nb), L(N * nb), Qt, Lt;
  for (auto& x : Q) x = xr();
  for (long i = 0; i < N; i++) for (size_t b = 0; b < nb; b++) L[i * nb + b] = pat == 0 ? xr() : pat == 1 ? (i % 5 == 0 ? Q[(i % M) * nb + b] : (uint8_t)xr()) : pat == 2 ? (uint8_t)(xr() & xr()) : ((i / 7) % 3 == 0 ? 0x5A : (uint8_t)xr());
  if (K % 8) { for (long i = 0; i < M; i++) Q[i * nb + nb - 1] &= (1 << (K % 8)) - 1; for (long i = 0; i < N; i++) L[i * nb + nb - 1] &= (1 << (K % 8)) - 1; }
  { std::vector<uint32_t> perm(N); for (long i = 0; i < N; i++) perm[i] = i; std::vector<int> lp(N); for (long i = 0; i < N; i++) lp[i] = bc::popcnt_bytes(&L[i * nb], nb);
    std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) { return lp[a] < lp[b]; }); std::vector<uint8_t> L2(L.size()); for (long i = 0; i < N; i++) memcpy(&L2[i * nb], &L[(size_t)perm[i] * nb], nb); L.swap(L2); }
  bc::pack_tiles(Q.data(), M, nb, nb, kc, 64, Qt); bc::pack_tiles(L.data(), N, nb, nb, kc, 128, Lt);
  int nQT = (M + 63) / 64, nLT = (N + 127) / 128;
  std::vector<uint16_t> lpop((size_t)nLT * 128, 0xFFFF); std::vector<int> bmin(nLT, 1 << 20), qpop(M);
  for (long l = 0; l < N; l++) { lpop[l] = bc::popcnt_bytes(&L[l * nb], nb); bmin[l / 128] = std::min(bmin[l / 128], (int)lpop[l]); }
  for (long q = 0; q < M; q++) qpop[q] = bc::popcnt_bytes(&Q[q * nb], nb);
  BcParams p{}; p.lib = up(Lt); p.qry = up(Qt); p.libPop = up(lpop); p.tileBmin = up(bmin); p.nLib = N; p.nQ = M; p.nLibTiles = nLT; p.nQTiles = nQT; p.kc = kc; p.LG = bc::pick_LG(kc, 1, 2);
  // massive exact ties stored contiguously can burst past the buffer: bc_topk reports it, the caller retries with a larger buffer
  int cap = bc_topk_cap(k); unsigned long long *dbuf = nullptr, *dthr; unsigned int *dcnt, *dovf; int* dra; unsigned ovf = 1;
  CK(cudaMalloc(&dthr, M * 8)); CK(cudaMalloc(&dcnt, M * 4)); CK(cudaMalloc(&dovf, 4)); CK(cudaMalloc(&dra, (size_t)nQT * 64 * 4));
  for (;; cap *= 4) { if (dbuf) cudaFree(dbuf); CK(cudaMalloc(&dbuf, (size_t)M * cap * 8)); ovf = bc_topk(p, k, cap, dbuf, dthr, dcnt, dra, dovf); CK(cudaDeviceSynchronize()); if (!ovf || cap >= 8192) break; }
  std::vector<unsigned long long> buf((size_t)M * cap); CK(cudaMemcpy(buf.data(), dbuf, buf.size() * 8, cudaMemcpyDeviceToHost));
  long bad = 0; int kk = std::min<long>(k, N);
  for (long q = 0; q < M; q++) {
    std::vector<std::pair<int, long>> ref(N); for (long l = 0; l < N; l++) ref[l] = {qpop[q] + lpop[l] - 2 * bc::and_popcnt(&Q[q * nb], &L[l * nb], nb), l};
    std::partial_sort(ref.begin(), ref.begin() + kk, ref.end());
    for (int i = 0; i < kk; i++) { unsigned long long key = buf[(size_t)q * cap + i]; int ham = qpop[q] + (int)(key >> 32) - BC_KEY_BIAS; bad += (ham != ref[i].first || (long)(uint32_t)key != ref[i].second); }
  }
  printf("M=%-5ld N=%-7ld K=%-5d k=%-4d pat=%d cap=%-5d overflow=%u : %s\n", M, N, K, k, pat, cap, ovf, (bad || ovf) ? "FAIL" : "ok"); total_fail += (bad || ovf) ? 1 : 0;
  cudaFree((void*)p.lib); cudaFree((void*)p.qry); cudaFree((void*)p.libPop); cudaFree((void*)p.tileBmin); cudaFree(dbuf); cudaFree(dcnt); cudaFree(dovf); cudaFree(dra);
}
int main() {
  for (int pat = 0; pat < 4; pat++) { run_case(100, 5000, 768, 10, pat); run_case(300, 60000, 1024, 100, pat); run_case(65, 20000, 256, 1, pat); }
  run_case(200, 200000, 768, 1000, 0); run_case(1000, 300000, 768, 10, 0); run_case(64, 100, 300, 10, 0); run_case(10, 50, 256, 100, 0); run_case(500, 100003, 1000, 37, 1);
  printf(total_fail ? "TOPK TESTS FAILED (%d)\n" : "ALL TOPK TESTS PASSED\n", total_fail); return total_fail != 0;
}
