// Minimal use of the engine: exact Hamming top-1 of M random queries in a library of N random K-bit codes.
// Build:  nvcc -O3 -std=c++17 -arch=sm_90a -Xcompiler -fopenmp,-march=native -o top1_search examples/top1_search.cu
// Run:    ./top1_search [N=1000000] [M=4096] [K=1024]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <algorithm>
#include "../kernels/bitcore.cuh"

template <typename T> static T* to_gpu(const std::vector<T>& v) {
  T* d = nullptr;
  if (cudaMalloc(&d, v.size() * sizeof(T)) || cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)) {
    printf("CUDA allocation/copy failed\n"); exit(2);
  }
  return d;
}

int main(int argc, char** argv) {
  const long N = argc > 1 ? atol(argv[1]) : 1000000, M = argc > 2 ? atol(argv[2]) : 4096;
  const int K = argc > 3 ? atoi(argv[3]) : 1024;
  const size_t nb = (K + 7) / 8;      // bytes per code in the natural layout: bit k = (byte[k/8] >> (k%8)) & 1
  const int kc = bc::kc_of(K);        // number of 256-bit chunks (K is zero-padded to kc*256 bits)

  // 1. Data in the natural layout. Every query is a library vector with ~5% of its bits flipped.
  std::mt19937_64 rng(1);
  std::vector<uint8_t> lib(N * nb), qry(M * nb);
  for (auto& x : lib) x = (uint8_t)rng();
  if (K % 8) for (long l = 0; l < N; l++) lib[l * nb + nb - 1] &= (1 << (K % 8)) - 1;
  std::vector<long> planted(M);
  for (long q = 0; q < M; q++) {
    planted[q] = rng() % N;
    memcpy(&qry[q * nb], &lib[planted[q] * nb], nb);
    for (int f = 0; f < K / 20; f++) { int b = rng() % K; qry[q * nb + b / 8] ^= 1 << (b % 8); }
  }

  // 2. Sort the library by popcount (keeps the per-tile bound tight; `perm` maps sorted position -> original id).
  std::vector<int> pop(N);
  for (long l = 0; l < N; l++) pop[l] = bc::popcnt_bytes(&lib[l * nb], nb);
  std::vector<uint32_t> perm(N); std::iota(perm.begin(), perm.end(), 0u);
  std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) { return pop[a] < pop[b]; });
  std::vector<uint8_t> sorted(N * nb);
  for (long l = 0; l < N; l++) memcpy(&sorted[l * nb], &lib[(size_t)perm[l] * nb], nb);

  // 3. Pack both operands into tensor-core tile order and build the per-vector / per-tile popcount tables.
  std::vector<uint8_t> libTiles, qryTiles;
  bc::pack_tiles(sorted.data(), N, nb, nb, kc, bc::LIB_TILE, libTiles);   // 128 vectors per library tile
  bc::pack_tiles(qry.data(), M, nb, nb, kc, bc::Q_TILE, qryTiles);        //  64 vectors per query tile
  const int nLibTiles = (int)((N + 127) / 128), nQTiles = (int)((M + 63) / 64);
  std::vector<uint16_t> libPop((size_t)nLibTiles * 128, 0xFFFF);          // padding entries = 0xFFFF
  std::vector<int> tileBmin(nLibTiles, 1 << 20);
  for (long l = 0; l < N; l++) { libPop[l] = (uint16_t)pop[perm[l]]; tileBmin[l / 128] = std::min(tileBmin[l / 128], pop[perm[l]]); }

  // 4. Launch. best[q] must start at 0; after the launch it holds a key that encodes (min Hamming, argmin).
  BcParams p{};
  p.lib = to_gpu(libTiles); p.qry = to_gpu(qryTiles); p.libPop = to_gpu(libPop); p.tileBmin = to_gpu(tileBmin);
  p.nLib = N; p.nQ = M; p.nLibTiles = nLibTiles; p.nQTiles = nQTiles; p.kc = kc;
  const int W = 1;                       // warpgroups per CTA
  p.LG = bc::pick_LG(kc, W, 2);          // library tiles resident per CTA (W=1, LG=2 is the fastest shape for search)
  std::vector<unsigned long long> best(M, 0);
  p.best = to_gpu(best);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  float ms = 0;
  for (int rep = 0; rep < 2; rep++) {    // rep 0 warms up; rep 1 is timed
    cudaMemset(p.best, 0, M * 8);
    cudaEventRecord(e0);
    if (bc_launch<BC_TOP1>(p, W) != cudaSuccess) { printf("launch failed (the engine needs an sm_90a GPU)\n"); return 2; }
    cudaEventRecord(e1);
    if (cudaEventSynchronize(e1) != cudaSuccess) { printf("kernel failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 2; }
    cudaEventElapsedTime(&ms, e0, e1);
  }
  cudaMemcpy(best.data(), p.best, M * 8, cudaMemcpyDeviceToHost);

  // 5. Decode: key = (2c - |l| + BC_KEY_BIAS) << 32 | ~l, where c = popcount(q AND l)  =>  Hamming = |q| + |l| - 2c.
  long hit = 0, bad = 0;
  for (long q = 0; q < M; q++) {
    const int qpop = bc::popcnt_bytes(&qry[q * nb], nb);
    const uint32_t sortedPos = 0xFFFFFFFFu - (uint32_t)best[q];
    const int hamming = qpop - ((int)(best[q] >> 32) - BC_KEY_BIAS);
    const long id = perm[sortedPos];
    hit += (id == planted[q]);
    if (q < 64) {                        // check the first queries against a brute-force CPU scan
      int bh = 1 << 30;
      for (long l = 0; l < N; l++) bh = std::min(bh, qpop + pop[l] - 2 * bc::and_popcnt(&qry[q * nb], &lib[l * nb], nb));
      bad += (bh != hamming);
    }
    if (q < 3) printf("query %ld: nearest library id %ld, Hamming distance %d (planted id %ld)\n", q, id, hamming, planted[q]);
  }
  printf("N=%ld M=%ld K=%d: %.3f ms, %.3e exact comparisons/s\n", N, M, K, ms, (double)N * M / (ms * 1e-3));
  printf("planted neighbour recovered for %ld / %ld queries; CPU check of 64 queries: %s\n", hit, M, bad ? "MISMATCH" : "ok");
  return bad != 0;
}
