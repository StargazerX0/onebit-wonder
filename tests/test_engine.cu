// Correctness gate: bitcore engine vs CPU reference, element-exact (integers, no tolerance).
// Covers random / all-0 / all-1 / sparse inputs, K not multiple of 256, M not multiple of 64, N not multiple of 128.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <tuple>
#include "../kernels/bitcore.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static uint64_t rng = 88172645463325252ull;
static inline uint64_t xr() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static int total_fail = 0;
static void gen(std::vector<uint8_t>& v, long n, int K, int pat) {
  size_t nb = (K + 7) / 8; v.assign(n * nb, 0);
  for (long i = 0; i < n; i++) for (size_t b = 0; b < nb; b++) {
    uint8_t x = pat == 0 ? xr() : pat == 1 ? 0 : pat == 2 ? 0xFF : pat == 3 ? (xr() & xr() & xr()) : (xr() | xr());
    if (pat == 5) x = ((i * 7 + b / 16) % 3 == 0) ? 0xFF : (uint8_t)xr();  // many duplicates / ties
    if (b == nb - 1 && K % 8) x &= (1 << (K % 8)) - 1;
    v[i * nb + b] = x;
  }
}
static void run_case(long M, long N, int K, int patQ, int patL, int W, int LGcap) {
  size_t nb = (K + 7) / 8; int kc = bc::kc_of(K);
  std::vector<uint8_t> Q, L, Qt, Lt; gen(Q, M, K, patQ); gen(L, N, K, patL);
  bc::pack_tiles(Q.data(), M, nb, nb, kc, 64, Qt); bc::pack_tiles(L.data(), N, nb, nb, kc, 128, Lt);
  int nQT = (M + 63) / 64, nLT = (N + 127) / 128;
  std::vector<uint16_t> lpop(nLT * 128, 0xFFFF); std::vector<int> bmin(nLT, 1 << 20), qpop(M);
  for (long l = 0; l < N; l++) { lpop[l] = bc::popcnt_bytes(&L[l * nb], nb); bmin[l / 128] = std::min(bmin[l / 128], (int)lpop[l]); }
  for (long q = 0; q < M; q++) qpop[q] = bc::popcnt_bytes(&Q[q * nb], nb);
  // CPU reference
  std::vector<int> C(M * N);
  for (long q = 0; q < M; q++) for (long l = 0; l < N; l++) C[q * N + l] = bc::and_popcnt(&Q[q * nb], &L[l * nb], nb);
  BcParams p{}; p.lib = up(Lt); p.qry = up(Qt); p.libPop = up(lpop); p.tileBmin = up(bmin);
  p.nLib = N; p.nQ = M; p.nLibTiles = nLT; p.nQTiles = nQT; p.kc = kc; p.LG = bc::pick_LG(kc, W, LGcap);
  int fails = 0;
  // --- dense
  { std::vector<int> z(M * N, -1); int* dd = up(z); p.dense = dd; CK(bc_launch<BC_DENSE>(p, W)); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(z.data(), dd, z.size() * 4, cudaMemcpyDeviceToHost)); long bad = 0; for (size_t i = 0; i < z.size(); i++) bad += z[i] != C[i];
    if (bad) { printf("  DENSE mismatch: %ld of %zu\n", bad, z.size()); fails++; } cudaFree(dd); }
  // --- top-1 Hamming
  { std::vector<unsigned long long> b(M, 0); auto* db = up(b); p.best = db; CK(bc_launch<BC_TOP1>(p, W)); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(b.data(), db, M * 8, cudaMemcpyDeviceToHost)); long bad = 0;
    for (long q = 0; q < M; q++) { int bh = 1 << 30; long bi = -1;
      for (long l = 0; l < N; l++) { int h = qpop[q] + lpop[l] - 2 * C[q * N + l]; if (h < bh) { bh = h; bi = l; } }
      long gi = 0xFFFFFFFFu - (uint32_t)b[q]; int gh = qpop[q] - ((int)(b[q] >> 32) - BC_KEY_BIAS);
      bad += (gi != bi || gh != bh); }
    if (bad) { printf("  TOP1 mismatch: %ld of %ld\n", bad, M); fails++; } cudaFree(db); }
  // --- threshold joins: (alpha, beta, gamma, triangular)
  int thH = K / 2 - K / 16;
  std::tuple<int, int, int, int> cfgs[] = {{10, 7, 0, 0} /*10c>=7(|q|+|l|): empty*/, {4, 1, 0, 0} /*Tanimoto>=1/3*/, {2, 1, thH, 0} /*Hamming<=thH*/,
                                           {1, 0, -(K / 4 + K / 32), 0} /*c>=t*/, {4, 1, 0, 1} /*Tanimoto>=1/3, q<l*/};
  for (auto [al, be, ga, tri] : cfgs) {
    std::vector<int> ra(nQT * 64, 1 << 30); for (long q = 0; q < M; q++) ra[q] = be * qpop[q] - ga;
    std::vector<std::tuple<uint32_t, uint32_t, int>> ref, got;
    for (long q = 0; q < M; q++) for (long l = 0; l < N; l++) { int c = C[q * N + l];
      if ((long)c * al >= (long)be * (qpop[q] + lpop[l]) - ga && !(tri && q >= l)) ref.emplace_back(q, l, c); }
    size_t cap = ref.size() + 16; std::vector<BcHit> out(cap); std::vector<unsigned long long> cnt(1, 0);
    auto* dout = up(out); auto* dcnt = up(cnt); auto* dra = up(ra);
    p.qRa = dra; p.out = dout; p.outCount = dcnt; p.outCap = cap; p.alpha = al; p.beta = be; p.triangular = tri;
    CK(bc_launch<BC_THRESH>(p, W)); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(cnt.data(), dcnt, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(out.data(), dout, cap * sizeof(BcHit), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < std::min<size_t>(cnt[0], cap); i++) got.emplace_back(out[i].q, out[i].l, out[i].c);
    std::sort(got.begin(), got.end());
    if (cnt[0] != ref.size() || got != ref) { printf("  THRESH(%d,%d,%d,tri=%d) mismatch: got %llu ref %zu\n", al, be, ga, tri, cnt[0], ref.size()); fails++; }
    cudaFree(dout); cudaFree(dcnt); cudaFree(dra); p.triangular = 0;
  }
  printf("M=%-5ld N=%-6ld K=%-5d patQ=%d patL=%d W=%d LG=%-2d : %s\n", M, N, K, patQ, patL, W, p.LG, fails ? "FAIL" : "ok");
  total_fail += fails;
  cudaFree((void*)p.lib); cudaFree((void*)p.qry); cudaFree((void*)p.libPop); cudaFree((void*)p.tileBmin);
}
int main() {
  struct { long M, N; int K; } shapes[] = {{64, 128, 256}, {1, 1, 1}, {3, 5, 7}, {100, 1000, 1000}, {65, 129, 257}, {200, 3000, 960},
                                           {777, 5000, 2048}, {130, 4613, 1024}, {513, 1537, 511}, {64, 20000, 1024}, {2000, 700, 768}};
  for (auto& s : shapes) {
    run_case(s.M, s.N, s.K, 0, 0, 4, 32);
    run_case(s.M, s.N, s.K, 3, 4, 4, 32);
  }
  for (int pat : {1, 2, 5}) { run_case(100, 1000, 1000, pat, pat, 4, 32); run_case(130, 700, 1024, 0, pat, 4, 32); run_case(130, 700, 1024, pat, 0, 4, 32); }
  for (int W : {1, 2, 3}) run_case(300, 5000, 1024, 0, 0, W, 32);
  for (int cap : {4, 8}) run_case(300, 5000, 1024, 5, 5, 4, cap);
  for (int cap : {1, 2, 3}) { run_case(300, 5000, 1024, 0, 0, 1, cap); run_case(1000, 3333, 960, 5, 5, 1, cap); }  // W=1 (4 CTAs/SM) configs
  run_case(300, 5000, 1024, 0, 5, 2, 6); run_case(5632, 30000, 1024, 0, 0, 1, 2);
  printf(total_fail ? "ENGINE TESTS FAILED (%d)\n" : "ALL ENGINE TESTS PASSED\n", total_fail);
  return total_fail != 0;
}
