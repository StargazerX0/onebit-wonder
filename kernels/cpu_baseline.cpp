// CPU baseline for exact binary similarity (bitcore).
//   (a) top-1 Hamming:  argmin_l popcount(q XOR l), ties -> lowest library index
//   (b) threshold join count: #pairs with 10*c >= 7*(|q|+|l|-c), c = popcount(q AND l)
//
// AVX-512 (F + VPOPCNTDQ + VBMI2 + IFMA), OpenMP, cache blocked.
//  * Library is re-laid out "lane-transposed": group g of 8 library vectors is stored as
//    W zmm words, zmm w holds 64-bit word w of the 8 vectors.  One query word is
//    broadcast ({1to8}) and XOR/AND-ed with that zmm -> 8 pair-words per 3 uops
//    (xor, vpopcntq, add) with no horizontal reduction.
//  * Register blocking: QB queries x 1 library group (QB accumulators, QB best/count regs).
//  * Top-1 key packing: key = (dist << 32) | lib_index built with one VPSHLDQ, merged with one
//    VPMINUQ -> lexicographic (dist, index) min, i.e. ties resolve to the lowest index exactly.
//  * Threshold test: x = (2^40 - 7|l| - 7|q|) + 17*c via one VPMADD52LUQ; pass iff x >= 2^40
//    (equivalent to 10c >= 7(|q|+|l|-c)); counted with a masked add.
//  * Cache blocking: work item = (library tile of ~256 KB [L2]) x (query chunk of ~32 KB [L1]),
//    scheduled dynamically over threads; per-thread per-query partial results merged at the end.
//  * W = K/64 is a template parameter (K = 256, 1024, 2048 instantiated) -> fully unrolled.
//
// usage: cpu_baseline M N K [threads]      (env: CPUB_QB (default 4/12/8 for K=256/1024/2048), CPUB_LT_KB, CPUB_QC_KB, CPUB_RUNS,
//                                           CPUB_CSV=path to append CSV rows)
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>

typedef uint64_t u64;

static void* amalloc(size_t bytes) {
  void* p = nullptr;
  if (posix_memalign(&p, 2 << 20, std::max<size_t>(bytes, 64))) { fprintf(stderr, "alloc fail\n"); exit(1); }
  return p;
}

// Deterministic xorshift64 fill (independent of thread count: one stream per 64K-word block).
static void gen(u64* v, size_t nwords, u64 seed) {
  const size_t BLK = 1 << 16;
  size_t nblk = (nwords + BLK - 1) / BLK;
#pragma omp parallel for schedule(static)
  for (size_t b = 0; b < nblk; b++) {
    u64 s = seed * 0x9E3779B97F4A7C15ull + b * 0xD1B54A32D192ED03ull + 1;
    for (int i = 0; i < 8; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; }
    size_t e = std::min(nwords, (b + 1) * BLK);
    for (size_t i = b * BLK; i < e; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v[i] = s; }
  }
}

struct Lib {             // lane-transposed library
  long N, G;             // vectors, groups of 8 (padded)
  int W;
  u64* t;                // [G][W][8]
  u64* bl;               // [G][8]  2^40 - 7*|l|
};

static Lib build_lib(const u64* L, long N, int W) {
  Lib lb; lb.N = N; lb.W = W; lb.G = (N + 7) / 8;
  lb.t = (u64*)amalloc(sizeof(u64) * lb.G * W * 8);
  lb.bl = (u64*)amalloc(sizeof(u64) * lb.G * 8);
#pragma omp parallel for schedule(static)
  for (long g = 0; g < lb.G; g++) {
    for (int j = 0; j < 8; j++) {
      long l = g * 8 + j; int pc = 0;
      for (int w = 0; w < W; w++) {
        u64 x = l < N ? L[l * W + w] : 0;
        lb.t[(g * W + w) * 8 + j] = x; pc += __builtin_popcountll(x);
      }
      lb.bl[g * 8 + j] = (1ull << 40) - 7ull * pc;
    }
  }
  return lb;
}

// ---------------------------------------------------------------- micro-kernels
// One pair-word step for 8 library vectors: acc += popcnt(l OP broadcast(qword)).
// Written as inline asm so the query word stays an embedded {1to8} memory broadcast operand
// (gcc otherwise hoists QB*W broadcasts out of the group loop and spills them to the stack).
// For W <= 4 (K = 256) the plain-intrinsic form is faster (the 4*QB broadcasts hoist into
// registers); for K >= 1024 the asm form is 15-20% faster (measured).
#define STEP_ASM(OP, ACC, L, QW)                                                          \
  do {                                                                                     \
    __m512i t_;                                                                            \
    asm(OP " %[m]%{1to8%}, %[l], %[t]\n\tvpopcntq %[t], %[t]\n\tvpaddq %[t], %[a], %[a]"  \
        : [a] "+v"(ACC), [t] "=&v"(t_) : [l] "v"(L), [m] "m"(QW));                         \
  } while (0)
#define STEP_INTRIN(OP, ACC, L, QW)                                                       \
  ACC = _mm512_add_epi64(ACC, _mm512_popcnt_epi64(OP[2] == 'x' ? _mm512_xor_si512(L, _mm512_set1_epi64(QW)) \
                                                                : _mm512_and_si512(L, _mm512_set1_epi64(QW))))
#define STEP(OP, ACC, L, QW)                                                              \
  do { if (W <= 4) STEP_INTRIN(OP, ACC, L, QW); else STEP_ASM(OP, ACC, L, QW); } while (0)
// top-1: queries q[0..QB) (row stride W words), groups [g0,g1), best[QB] keys in/out.
template <int W, int QB, bool MASKED>
static inline void top1_mk(const u64* __restrict q, const u64* __restrict lt, long g0, long g1,
                           __m512i* best, __mmask8 tailm) {
  __m512i b[QB];
  for (int i = 0; i < QB; i++) b[i] = best[i];
  const __m512i lane = _mm512_set_epi64(7ull << 32, 6ull << 32, 5ull << 32, 4ull << 32,
                                        3ull << 32, 2ull << 32, 1ull << 32, 0);
  const __m512i step = _mm512_set1_epi64(8ull << 32);
  __m512i idx = _mm512_add_epi64(_mm512_set1_epi64((u64)(g0 * 8) << 32), lane);
  for (long g = g0; g < g1; g++) {
    const u64* lg = lt + g * W * 8;
    __m512i acc[QB];
    for (int i = 0; i < QB; i++) acc[i] = _mm512_setzero_si512();
#pragma GCC unroll 64
    for (int w = 0; w < W; w++) {
      __m512i l = _mm512_load_si512((const void*)(lg + w * 8));
#pragma GCC unroll 32
      for (int i = 0; i < QB; i++)
        STEP("vpxorq", acc[i], l, q[i * W + w]);
    }
#pragma GCC unroll 32
    for (int i = 0; i < QB; i++) {
      __m512i key = _mm512_shldi_epi64(acc[i], idx, 32);  // (dist<<32) | index
      if (MASKED) key = _mm512_mask_mov_epi64(_mm512_set1_epi64(-1), tailm, key);
      b[i] = _mm512_min_epu64(b[i], key);
    }
    idx = _mm512_add_epi64(idx, step);
  }
  for (int i = 0; i < QB; i++) best[i] = b[i];
}

// threshold count: q7[i] = 7*|q_i|.
template <int W, int QB, bool MASKED>
static inline void thr_mk(const u64* __restrict q, const u64* __restrict q7, const u64* __restrict lt,
                          const u64* __restrict bl, long g0, long g1, __m512i* cnt, __mmask8 tailm) {
  __m512i c[QB];
  for (int i = 0; i < QB; i++) c[i] = cnt[i];
  const __m512i k17 = _mm512_set1_epi64(17), lim = _mm512_set1_epi64(1ull << 40), one = _mm512_set1_epi64(1);
  for (long g = g0; g < g1; g++) {
    const u64* lg = lt + g * W * 8;
    __m512i acc[QB];
    for (int i = 0; i < QB; i++) acc[i] = _mm512_setzero_si512();
#pragma GCC unroll 64
    for (int w = 0; w < W; w++) {
      __m512i l = _mm512_load_si512((const void*)(lg + w * 8));
#pragma GCC unroll 32
      for (int i = 0; i < QB; i++)
        STEP("vpandq", acc[i], l, q[i * W + w]);
    }
    __m512i b = _mm512_load_si512((const void*)(bl + g * 8));
#pragma GCC unroll 32
    for (int i = 0; i < QB; i++) {
      __m512i x = _mm512_madd52lo_epu64(_mm512_sub_epi64(b, _mm512_set1_epi64(q7[i])), acc[i], k17);
      __mmask8 m = _mm512_cmpge_epu64_mask(x, lim);
      if (MASKED) m &= tailm;
      c[i] = _mm512_mask_add_epi64(c[i], m, c[i], one);
    }
  }
  for (int i = 0; i < QB; i++) cnt[i] = c[i];
}

// ---------------------------------------------------------------- drivers
struct Cfg { long LTg; long QC; int nth; };   // library tile (groups), query chunk (queries, multiple of QB)

// Q: padded to Mp (multiple of QB) rows. Returns best key per query (index in low 32 bits).
template <int W, int QB>
static void run_top1(const u64* Q, long M, long Mp, const Lib& lb, const Cfg& cf, std::vector<u64>& out) {
  long nLT = (lb.G + cf.LTg - 1) / cf.LTg, nQC = (Mp + cf.QC - 1) / cf.QC, ntask = nLT * nQC;
  long Gfull = lb.N / 8; __mmask8 tailm = (__mmask8)((1u << (lb.N % 8)) - 1);
  int nth = cf.nth;
  std::vector<u64> part((size_t)nth * Mp);
#pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    u64* my = &part[(size_t)tid * Mp];
    for (long i = 0; i < Mp; i++) my[i] = ~0ull;
#pragma omp for schedule(dynamic, 1) nowait
    for (long t = 0; t < ntask; t++) {
      long lt = t / nQC, qc = t % nQC;           // consecutive tasks share a library tile
      long g0 = lt * cf.LTg, g1 = std::min(lb.G, g0 + cf.LTg);
      long ge = std::min(g1, Gfull);              // full groups end
      long q0 = qc * cf.QC, q1 = std::min(Mp, q0 + cf.QC);
      for (long qq = q0; qq < q1; qq += QB) {
        __m512i b[QB];
        for (int i = 0; i < QB; i++) b[i] = _mm512_set1_epi64(-1);
        if (ge > g0) top1_mk<W, QB, false>(Q + qq * W, lb.t, g0, ge, b, 0xff);
        if (g1 > ge) top1_mk<W, QB, true>(Q + qq * W, lb.t, ge, g1, b, tailm);
        for (int i = 0; i < QB; i++) { u64 k = _mm512_reduce_min_epu64(b[i]); if (k < my[qq + i]) my[qq + i] = k; }
      }
    }
  }
  out.assign(M, ~0ull);
#pragma omp parallel for num_threads(nth) schedule(static)
  for (long i = 0; i < M; i++) {
    u64 k = ~0ull;
    for (int t = 0; t < nth; t++) k = std::min(k, part[(size_t)t * Mp + i]);
    out[i] = k;
  }
}

template <int W, int QB>
static unsigned long long run_thr(const u64* Q, const u64* q7, long M, long Mp, const Lib& lb, const Cfg& cf) {
  long nLT = (lb.G + cf.LTg - 1) / cf.LTg, nQC = (Mp + cf.QC - 1) / cf.QC, ntask = nLT * nQC;
  long Gfull = lb.N / 8; __mmask8 tailm = (__mmask8)((1u << (lb.N % 8)) - 1);
  unsigned long long total = 0;
#pragma omp parallel num_threads(cf.nth) reduction(+ : total)
  {
#pragma omp for schedule(dynamic, 1) nowait
    for (long t = 0; t < ntask; t++) {
      long lt = t / nQC, qc = t % nQC;
      long g0 = lt * cf.LTg, g1 = std::min(lb.G, g0 + cf.LTg);
      long ge = std::min(g1, Gfull);
      long q0 = qc * cf.QC, q1 = std::min(Mp, q0 + cf.QC);
      for (long qq = q0; qq < q1; qq += QB) {
        __m512i c[QB];
        for (int i = 0; i < QB; i++) c[i] = _mm512_setzero_si512();
        if (ge > g0) thr_mk<W, QB, false>(Q + qq * W, q7 + qq, lb.t, lb.bl, g0, ge, c, 0xff);
        if (g1 > ge) thr_mk<W, QB, true>(Q + qq * W, q7 + qq, lb.t, lb.bl, ge, g1, c, tailm);
        for (int i = 0; i < QB; i++) if (qq + i < M) total += _mm512_reduce_add_epi64(c[i]);
      }
    }
  }
  return total;
}

// ---------------------------------------------------------------- scalar reference
static void ref_top1(const u64* Q, long M, const u64* L, long N, int W, std::vector<u64>& out) {
  out.assign(M, 0);
#pragma omp parallel for schedule(dynamic)
  for (long i = 0; i < M; i++) {
    long bi = -1; int bd = 1 << 30;
    for (long l = 0; l < N; l++) {
      int d = 0;
      for (int w = 0; w < W; w++) d += __builtin_popcountll(Q[i * W + w] ^ L[l * W + w]);
      if (d < bd) { bd = d; bi = l; }
    }
    out[i] = ((u64)bd << 32) | (u64)bi;
  }
}
static unsigned long long ref_thr(const u64* Q, long M, const u64* L, long N, int W) {
  unsigned long long cnt = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : cnt)
  for (long i = 0; i < M; i++) {
    int pq = 0;
    for (int w = 0; w < W; w++) pq += __builtin_popcountll(Q[i * W + w]);
    for (long l = 0; l < N; l++) {
      int c = 0, pl = 0;
      for (int w = 0; w < W; w++) { c += __builtin_popcountll(Q[i * W + w] & L[l * W + w]); pl += __builtin_popcountll(L[l * W + w]); }
      if (10 * c >= 7 * (pq + pl - c)) cnt++;
    }
  }
  return cnt;
}

// ---------------------------------------------------------------- harness
struct Problem {
  long M, Mp, N; int W;
  u64 *Q, *L, *q7;
};
static Problem make_problem(long M, long N, int W, int QB, bool plant) {
  Problem p; p.M = M; p.N = N; p.W = W; p.Mp = (M + QB - 1) / QB * QB;
  p.Q = (u64*)amalloc(sizeof(u64) * p.Mp * W); p.L = (u64*)amalloc(sizeof(u64) * (size_t)N * W);
  memset(p.Q, 0, sizeof(u64) * p.Mp * W);
  gen(p.Q, (size_t)M * W, 1); gen(p.L, (size_t)N * W, 2);
  if (plant) {  // plant near-duplicates (and exact ties) so both tasks have non-trivial answers
    u64 s = 12345;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (long i = 0; i < M; i += 3) {
      long l = rnd() % N; int flips = rnd() % (W * 64 / 5);
      memcpy(&p.L[l * W], &p.Q[i * W], 8 * W);
      for (int f = 0; f < flips; f++) { u64 b = rnd() % (W * 64); p.L[l * W + b / 64] ^= 1ull << (b % 64); }
      if (i % 2 == 0) { long l2 = rnd() % N; memcpy(&p.L[l2 * W], &p.L[l * W], 8 * W); }  // exact duplicate -> tie
    }
  }
  p.q7 = (u64*)amalloc(sizeof(u64) * p.Mp);
  for (long i = 0; i < p.Mp; i++) {
    int pc = 0;
    for (int w = 0; w < W; w++) pc += __builtin_popcountll(p.Q[i * W + w]);
    p.q7[i] = 7ull * pc;
  }
  return p;
}
static void free_problem(Problem& p) { free(p.Q); free(p.L); free(p.q7); }

static Cfg make_cfg(int K, int QB, int nth) {
  const char* e;
  long ltkb = (e = getenv("CPUB_LT_KB")) ? atol(e) : 256, qckb = (e = getenv("CPUB_QC_KB")) ? atol(e) : 32;
  Cfg c; c.nth = nth;
  long bpv = K / 8;
  c.LTg = std::max(1L, ltkb * 1024 / bpv / 8);
  c.QC = std::max((long)QB, qckb * 1024 / bpv / QB * QB);
  return c;
}

template <int W, int QB>
static int bench(long M, long N, int nth, int runs, const char* csv) {
  const int K = W * 64;
  Cfg cf = make_cfg(K, QB, nth);
  // ---- 1. exact verification of the SIMD paths against the scalar reference
  for (int pass = 0; pass < 2; pass++) {
    long vM = pass ? 197 : 200, vN = pass ? 5003 : 5000;   // second pass: ragged M (not multiple of QB) and N (not multiple of 8)
    Problem v = make_problem(vM, vN, W, QB, true);
    Lib vl = build_lib(v.L, vN, W);
    Cfg vc = cf; vc.LTg = 37; vc.QC = QB * 3;               // small tiles so many tiles / tails are exercised
    std::vector<u64> got, ref;
    run_top1<W, QB>(v.Q, vM, v.Mp, vl, vc, got);
    ref_top1(v.Q, vM, v.L, vN, W, ref);
    long bad = 0;
    for (long i = 0; i < vM; i++) bad += got[i] != ref[i];
    unsigned long long gt = run_thr<W, QB>(v.Q, v.q7, vM, v.Mp, vl, vc), rt = ref_thr(v.Q, vM, v.L, vN, W);
    printf("verify K=%d M=%ld N=%ld: top1 mismatches=%ld/%ld  thresh count simd=%llu ref=%llu  -> %s\n",
           K, vM, vN, bad, vM, gt, rt, (bad == 0 && gt == rt) ? "PASS" : "FAIL");
    if (bad || gt != rt) return 2;
    free(vl.t); free(vl.bl); free_problem(v);
  }
  // ---- 2. benchmark
  double t0 = omp_get_wtime();
  Problem p = make_problem(M, N, W, QB, false);
  double t1 = omp_get_wtime();
  Lib lb = build_lib(p.L, N, W);
  double t2 = omp_get_wtime();
  printf("data gen %.3f s, library transpose+popcount (index build, not timed below) %.3f s\n", t1 - t0, t2 - t1);
  printf("config: M=%ld N=%ld K=%d threads=%d QB=%d libtile=%ld vecs (%ld KB) qchunk=%ld (%ld KB) OMP_PROC_BIND=%s OMP_PLACES=%s\n",
         M, N, K, nth, QB, cf.LTg * 8, cf.LTg * 8 * K / 8 / 1024, cf.QC, cf.QC * K / 8 / 1024,
         getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "unset", getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "unset");
  double pairs = (double)M * (double)N;
  std::vector<u64> out;
  double bt = 1e30, bth = 1e30; unsigned long long cnt = 0;
  run_top1<W, QB>(p.Q, M, p.Mp, lb, cf, out);  // warm-up
  for (int r = 0; r < runs; r++) {
    double a = omp_get_wtime(); run_top1<W, QB>(p.Q, M, p.Mp, lb, cf, out); double b = omp_get_wtime();
    bt = std::min(bt, b - a);
  }
  for (int r = 0; r < runs; r++) {
    double a = omp_get_wtime(); cnt = run_thr<W, QB>(p.Q, p.q7, M, p.Mp, lb, cf); double b = omp_get_wtime();
    bth = std::min(bth, b - a);
  }
  // spot-check a few benchmark queries against the scalar reference (exactness on the real run)
  {
    long nchk = std::min(M, 4L); std::vector<u64> ref;
    ref_top1(p.Q, nchk, p.L, N, W, ref);
    for (long i = 0; i < nchk; i++) if (ref[i] != out[i]) { printf("SPOT-CHECK FAIL q=%ld\n", i); return 3; }
  }
  printf("top1   : best of %d = %.4f s  %.4e pairs/s  %.4e bit-ops/s   (q0 -> idx %u dist %u; spot-check vs scalar OK)\n",
         runs, bt, pairs / bt, pairs / bt * K, (unsigned)(out[0] & 0xffffffff), (unsigned)(out[0] >> 32));
  printf("thresh : best of %d = %.4f s  %.4e pairs/s  %.4e bit-ops/s   (count = %llu)\n",
         runs, bth, pairs / bth, pairs / bth * K, cnt);
  if (csv) {
    FILE* f = fopen(csv, "a");
    if (f) {
      fprintf(f, "cpu_avx512_vpopcntdq,top1,%ld,%ld,%d,%d,%.6f,%.6e,%.6e\n", M, N, K, nth, bt, pairs / bt, pairs / bt * K);
      fprintf(f, "cpu_avx512_vpopcntdq,thresh0.7,%ld,%ld,%d,%d,%.6f,%.6e,%.6e\n", M, N, K, nth, bth, pairs / bth, pairs / bth * K);
      fclose(f);
    }
  }
  free(lb.t); free(lb.bl); free_problem(p);
  return 0;
}

template <int W>
static int dispatch_qb(int qb, long M, long N, int nth, int runs, const char* csv) {
  switch (qb) {
    case 4: return bench<W, 4>(M, N, nth, runs, csv);
    case 6: return bench<W, 6>(M, N, nth, runs, csv);
    case 8: return bench<W, 8>(M, N, nth, runs, csv);
    case 10: return bench<W, 10>(M, N, nth, runs, csv);
    case 12: return bench<W, 12>(M, N, nth, runs, csv);
    case 14: return bench<W, 14>(M, N, nth, runs, csv);
    default: fprintf(stderr, "QB must be one of 4,6,8,10,12,14\n"); return 1;
  }
}

int main(int argc, char** argv) {
  if (argc < 4) { printf("usage: %s M N K [threads]\n", argv[0]); return 1; }
  long M = atol(argv[1]), N = atol(argv[2]); int K = atoi(argv[3]);
  int nth = argc > 4 ? atoi(argv[4]) : omp_get_max_threads();
  omp_set_num_threads(nth);
  const char* e;
  int qb = (e = getenv("CPUB_QB")) ? atoi(e) : (K == 256 ? 4 : K == 1024 ? 12 : 8);  // tuned defaults
  int runs = (e = getenv("CPUB_RUNS")) ? atoi(e) : 3;
  const char* csv = getenv("CPUB_CSV");
  if (N >= (1L << 32)) { fprintf(stderr, "N must be < 2^32\n"); return 1; }
  switch (K) {
    case 256: return dispatch_qb<4>(qb, M, N, nth, runs, csv);
    case 1024: return dispatch_qb<16>(qb, M, N, nth, runs, csv);
    case 2048: return dispatch_qb<32>(qb, M, N, nth, runs, csv);
    default: fprintf(stderr, "K must be 256, 1024 or 2048\n"); return 1;
  }
}
