// usage: bruteforce_pairs <hashes.bin> <N> <T> <threads> <out_pairs.bin> [truth_pairs.bin]
// Exact CPU all-pairs Hamming join (O(N^2), tiled, OpenMP) over the first N 256-bit hashes; writes every pair with
// d <= T as 12-byte records {uint32 i, uint32 j (i<j), int32 d} sorted by (i,j). Independent check of the GPU engine's
// pairs file: if a truth file is given, reports how many truth pairs (d<=T) are missing / extra / have a wrong distance.
// ~2e12 pair tests for N=2M: about a minute on 64 threads (the inner loop auto-vectorises with AVX-512).
// build: `make` at the repository root (binary $BUILD/bruteforce_pairs)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <chrono>
#include <omp.h>
struct H { uint64_t w[4]; };
static inline int ham(const H& a, const H& b) {
  return __builtin_popcountll(a.w[0] ^ b.w[0]) + __builtin_popcountll(a.w[1] ^ b.w[1]) +
         __builtin_popcountll(a.w[2] ^ b.w[2]) + __builtin_popcountll(a.w[3] ^ b.w[3]);
}
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s hashes.bin N T threads out_pairs.bin [truth_pairs.bin]\n", argv[0]); return 1; }
  long N = atol(argv[2]); int T = atoi(argv[3]); omp_set_num_threads(atoi(argv[4]));
  std::vector<H> h(N);
  FILE* f = fopen(argv[1], "rb"); if (!f || (long)fread(h.data(), 32, N, f) != N) { fprintf(stderr, "cannot read %ld hashes\n", N); return 1; } fclose(f);
  auto t0 = std::chrono::steady_clock::now();
  const long TI = 512, TJ = 8192; long nI = (N + TI - 1) / TI, nJ = (N + TJ - 1) / TJ;
  std::vector<std::vector<uint64_t>> res(omp_get_max_threads());
#pragma omp parallel
  {
    auto& out = res[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 1) collapse(2)
    for (long bj = 0; bj < nJ; bj++)
      for (long bi = 0; bi < nI; bi++) {
        long i0 = bi * TI, i1 = std::min(N, i0 + TI), j0 = bj * TJ, j1 = std::min(N, j0 + TJ);
        if (j1 <= i0 + 1) continue;  // whole tile has j <= i
        for (long i = i0; i < i1; i++) {
          const H a = h[i]; long js = std::max(j0, i + 1);
          for (long j = js; j < j1; j++) if (ham(a, h[j]) <= T) out.push_back((uint64_t)i << 32 | j);
        }
      }
  }
  std::vector<uint64_t> all; for (auto& v : res) all.insert(all.end(), v.begin(), v.end());
  std::sort(all.begin(), all.end());
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("N=%ld T=%d pairs=%zu seconds=%.1f\n", N, T, all.size(), secs);
  FILE* o = fopen(argv[5], "wb");
  for (uint64_t p : all) { uint32_t r[3] = {(uint32_t)(p >> 32), (uint32_t)p, (uint32_t)ham(h[p >> 32], h[(uint32_t)p])}; fwrite(r, 12, 1, o); }
  fclose(o);
  if (argc > 6) {
    FILE* g = fopen(argv[6], "rb"); uint32_t r[3]; std::vector<uint64_t> tr; long wrongd = 0;
    while (fread(r, 12, 1, g) == 1) {
      if ((int32_t)r[2] > T || r[1] >= (uint64_t)N) continue;  // only pairs inside the first N rows
      tr.push_back((uint64_t)r[0] << 32 | r[1]);
      if (ham(h[r[0]], h[r[1]]) != (int32_t)r[2]) wrongd++;
    }
    fclose(g); std::sort(tr.begin(), tr.end());
    std::vector<uint64_t> miss, extra;
    std::set_difference(all.begin(), all.end(), tr.begin(), tr.end(), std::back_inserter(miss));
    std::set_difference(tr.begin(), tr.end(), all.begin(), all.end(), std::back_inserter(extra));
    printf("truth(d<=T)=%zu  missing_from_truth=%zu  in_truth_but_not_found=%zu  wrong_distance=%ld\n", tr.size(), miss.size(), extra.size(), wrongd);
    for (size_t q = 0; q < miss.size() && q < 10; q++) printf("  missing: %u %u d=%d\n", (uint32_t)(miss[q] >> 32), (uint32_t)miss[q], ham(h[miss[q] >> 32], h[(uint32_t)miss[q]]));
  }
  return 0;
}
