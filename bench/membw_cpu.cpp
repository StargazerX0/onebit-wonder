// STREAM-like multithreaded memory bandwidth probe (bitcore CPU baseline).
// usage: membw [n_doubles_per_array=2^29] [reps=10]       threads: OMP_NUM_THREADS
// Reports best-of-reps GB/s (1 GB = 1e9 B) with STREAM byte counting:
//   copy  c[i]=a[i]           16 B/elem      triad a[i]=b[i]+s*c[i]   24 B/elem
//   read  sum+=a[i]            8 B/elem      (read-only, closest to the similarity workload)
// Arrays are first-touched with the same static schedule as the kernels (NUMA-local).
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

int main(int argc, char** argv) {
  long n = argc > 1 ? atol(argv[1]) : (1L << 29);
  int reps = argc > 2 ? atoi(argv[2]) : 10;
  double *a, *b, *c;
  if (posix_memalign((void**)&a, 2 << 20, n * 8) || posix_memalign((void**)&b, 2 << 20, n * 8) ||
      posix_memalign((void**)&c, 2 << 20, n * 8)) { fprintf(stderr, "alloc fail\n"); return 1; }
#pragma omp parallel for schedule(static)
  for (long i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.5; }
  double bc = 1e30, bt = 1e30, br = 1e30, sink = 0;
  for (int r = 0; r < reps; r++) {
    double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) c[i] = a[i];
    double t1 = omp_get_wtime();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
    double t2 = omp_get_wtime();
    double s = 0;
#pragma omp parallel for schedule(static) reduction(+ : s)
    for (long i = 0; i < n; i++) s += b[i];
    double t3 = omp_get_wtime();
    sink += s;
    bc = std::min(bc, t1 - t0); bt = std::min(bt, t2 - t1); br = std::min(br, t3 - t2);
  }
  printf("membw: threads=%d arrays=3 x %.2f GB, best of %d\n", omp_get_max_threads(), n * 8 / 1e9, reps);
  printf("copy  %.1f GB/s\ntriad %.1f GB/s\nread  %.1f GB/s\n(sink %g)\n", 16.0 * n / bc / 1e9, 24.0 * n / bt / 1e9,
         8.0 * n / br / 1e9, sink * 0);
  return 0;
}
