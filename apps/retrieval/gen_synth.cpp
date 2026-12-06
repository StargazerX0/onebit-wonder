// gen_synth_retrieval: synthetic data for `retrieve` (no download needed). Writes, into outdir:
//   base.f32     N x D float32 unit vectors      queries.f32  Q x D float32 unit vectors (drawn like the base, not in it)
//   gt.i32       Q x 100 int32 exact top-100 base ids by float inner product, best first (CPU brute force)
// Vectors are clustered: C random unit centres; each vector = normalize(centre + sigma * gaussian noise / sqrt(D)).
// This is only a functional test of the pipeline; recall/QPS on it say nothing about real embeddings.
// usage: gen_synth_retrieval outdir [N=200000] [D=1024] [Q=1000] [C=1000] [sigma=1.0] [seed=1]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>
#include <omp.h>

static bool write_file(const std::string& p, const void* d, size_t bytes) {
  FILE* f = fopen(p.c_str(), "wb");
  if (!f) { perror(p.c_str()); return false; }
  bool ok = fwrite(d, 1, bytes, f) == bytes;
  ok = (fclose(f) == 0) && ok;
  if (!ok) fprintf(stderr, "write failed: %s\n", p.c_str());
  return ok;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s outdir [N=200000] [D=1024] [Q=1000] [C=1000] [sigma=1.0] [seed=1]\n"
                    "  writes outdir/base.f32 (N x D), outdir/queries.f32 (Q x D), outdir/gt.i32 (Q x 100)\n", argv[0]);
    return 1;
  }
  std::string dir = argv[1];
  long N = argc > 2 ? atol(argv[2]) : 200000;
  int D = argc > 3 ? atoi(argv[3]) : 1024;
  int Q = argc > 4 ? atoi(argv[4]) : 1000;
  int C = argc > 5 ? atoi(argv[5]) : 1000;
  float sigma = argc > 6 ? atof(argv[6]) : 1.0f;
  uint64_t seed = argc > 7 ? strtoull(argv[7], nullptr, 10) : 1;
  const int GK = 100;
  if (N < GK || D <= 0 || Q <= 0 || C <= 0 || sigma < 0) { fprintf(stderr, "need N >= 100, D, Q, C > 0, sigma >= 0\n"); return 1; }
  auto t0 = std::chrono::steady_clock::now();

  // cluster centres
  std::vector<float> cen((size_t)C * D);
  { std::mt19937_64 g(seed); std::normal_distribution<float> nd(0.f, 1.f);
    for (int c = 0; c < C; c++) { double n = 0; float* v = &cen[(size_t)c * D]; for (int d = 0; d < D; d++) { v[d] = nd(g); n += (double)v[d] * v[d]; }
      float s = 1.0f / sqrt(n); for (int d = 0; d < D; d++) v[d] *= s; } }
  // rows 0..N-1 = base, rows N..N+Q-1 = queries; each row gets its own RNG stream (deterministic for any thread count)
  std::vector<float> base((size_t)N * D), qf((size_t)Q * D);
  const float ns = sigma / sqrtf((float)D);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < N + Q; i++) {
    std::mt19937_64 g(seed * 0x9E3779B97F4A7C15ull + 1 + i); std::normal_distribution<float> nd(0.f, 1.f);
    int c = (int)(g() % C); float* v = i < N ? &base[(size_t)i * D] : &qf[(size_t)(i - N) * D]; const float* m = &cen[(size_t)c * D];
    double n = 0; for (int d = 0; d < D; d++) { v[d] = m[d] + ns * nd(g); n += (double)v[d] * v[d]; }
    float s = 1.0f / sqrt(n); for (int d = 0; d < D; d++) v[d] *= s;
  }
  // exact top-100 by inner product (float32 dot products, ties broken by smaller id)
  std::vector<int32_t> gt((size_t)Q * GK);
#pragma omp parallel
  {
    std::vector<std::pair<float, int32_t>> sc(N);
#pragma omp for schedule(dynamic, 4)
    for (int q = 0; q < Q; q++) {
      const float* qv = &qf[(size_t)q * D];
      for (long i = 0; i < N; i++) { const float* b = &base[(size_t)i * D]; float s = 0; for (int d = 0; d < D; d++) s += qv[d] * b[d]; sc[i] = {-s, (int32_t)i}; }
      std::partial_sort(sc.begin(), sc.begin() + GK, sc.end());
      for (int k = 0; k < GK; k++) gt[(size_t)q * GK + k] = sc[k].second;
    }
  }
  if (!write_file(dir + "/base.f32", base.data(), base.size() * 4) || !write_file(dir + "/queries.f32", qf.data(), qf.size() * 4) ||
      !write_file(dir + "/gt.i32", gt.data(), gt.size() * 4)) return 1;
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "wrote %s/{base.f32 (%ld x %d), queries.f32 (%d x %d), gt.i32 (%d x %d)}; C=%d sigma=%.2f seed=%llu; %.1f s on %d threads\n",
          dir.c_str(), N, D, Q, D, Q, GK, C, sigma, (unsigned long long)seed, sec, omp_get_max_threads());
  return 0;
}
