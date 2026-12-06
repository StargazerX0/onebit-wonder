// CPU kernels for the ORB place-recognition baselines (experiments/orb).
// Built as a shared library and called from Python via ctypes (see orbcpu.py).
//
//  (1) Exact brute-force Hamming top-2 for 256-bit descriptors, AVX-512 VPOPCNTDQ + OpenMP.
//      Same design as kernels/cpu_baseline.cpp (lane-transposed library, 8 library vectors per zmm,
//      {1to8} memory-broadcast query words, QB queries register-blocked, L2 library tiles x
//      L1 query chunks, dynamic scheduling), with a top-2 epilogue:
//        key = (dist << 32) | lib_row       (VPSHLDQ)
//        t = max(b1,key); b1 = min(b1,key); b2 = min(b2,t)     (per lane, unsigned)
//      -> exact lexicographic (dist,row) top-2: ties go to the LOWEST library row.
//  (2) Scalar reference top-2 (same tie rule) for verification.
//  (3) DBoW2-style vocabulary transform (descend a k-ary tree, first child with the minimum
//      Hamming distance wins, as in DBoW2 TemplatedVocabulary::transform).
//  (4) DBoW2 L1 score through an inverted file: s(v,w) = sum_common min(v_i, w_i), which equals
//      DBoW2's L1Scoring 1 - 0.5*|v-w|_1 for L1-normalised non-negative vectors.
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

typedef uint64_t u64;
typedef uint32_t u32;
static const int W = 4;  // 256 bits = 4 x u64

static void* amalloc(size_t bytes) {
  void* p = nullptr;
  if (posix_memalign(&p, 2 << 20, std::max<size_t>(bytes, 64))) { fprintf(stderr, "alloc fail\n"); exit(1); }
  return p;
}

struct Lib { long N, G; u64* t; };

extern "C" void* lib_build(const uint8_t* Lb, long N, int nth) {
  const u64* L = (const u64*)Lb;
  Lib* lb = new Lib; lb->N = N; lb->G = (N + 7) / 8;
  lb->t = (u64*)amalloc(sizeof(u64) * lb->G * W * 8);
#pragma omp parallel for schedule(static) num_threads(nth)
  for (long g = 0; g < lb->G; g++)
    for (int j = 0; j < 8; j++) {
      long l = g * 8 + j;
      for (int w = 0; w < W; w++) lb->t[(g * W + w) * 8 + j] = l < N ? L[l * W + w] : 0;
    }
  return lb;
}
extern "C" void lib_free(void* p) { Lib* lb = (Lib*)p; free(lb->t); delete lb; }

#define STEP_ASM(ACC, L, QW)                                                              \
  do {                                                                                     \
    __m512i t_;                                                                            \
    asm("vpxorq %[m]%{1to8%}, %[l], %[t]\n\tvpopcntq %[t], %[t]\n\tvpaddq %[t], %[a], %[a]" \
        : [a] "+v"(ACC), [t] "=&v"(t_) : [l] "v"(L), [m] "m"(QW));                         \
  } while (0)

template <int QB, bool MASKED>
static inline void top2_mk(const u64* __restrict q, const u64* __restrict lt, long g0, long g1,
                           __m512i* B1, __m512i* B2, __mmask8 tailm) {
  __m512i b1[QB], b2[QB];
  for (int i = 0; i < QB; i++) { b1[i] = B1[i]; b2[i] = B2[i]; }
  const __m512i lane = _mm512_set_epi64(7ull << 32, 6ull << 32, 5ull << 32, 4ull << 32,
                                        3ull << 32, 2ull << 32, 1ull << 32, 0);
  const __m512i step = _mm512_set1_epi64(8ull << 32);
  __m512i idx = _mm512_add_epi64(_mm512_set1_epi64((u64)(g0 * 8) << 32), lane);
  for (long g = g0; g < g1; g++) {
    const u64* lg = lt + g * W * 8;
    __m512i acc[QB];
    for (int i = 0; i < QB; i++) acc[i] = _mm512_setzero_si512();
#pragma GCC unroll 4
    for (int w = 0; w < W; w++) {
      __m512i l = _mm512_load_si512((const void*)(lg + w * 8));
#pragma GCC unroll 16
      for (int i = 0; i < QB; i++) STEP_ASM(acc[i], l, q[i * W + w]);
    }
#pragma GCC unroll 16
    for (int i = 0; i < QB; i++) {
      __m512i key = _mm512_shldi_epi64(acc[i], idx, 32);  // (dist<<32) | row
      if (MASKED) key = _mm512_mask_mov_epi64(_mm512_set1_epi64(-1), tailm, key);
      __m512i t = _mm512_max_epu64(b1[i], key);
      b1[i] = _mm512_min_epu64(b1[i], key);
      b2[i] = _mm512_min_epu64(b2[i], t);
    }
    idx = _mm512_add_epi64(idx, step);
  }
  for (int i = 0; i < QB; i++) { B1[i] = b1[i]; B2[i] = b2[i]; }
}

static inline void ins2(u64& m1, u64& m2, u64 k) {
  if (k < m1) { m2 = m1; m1 = k; } else if (k < m2 && k != m1) m2 = k;
}

static int g_qb = 8;  // fastest measured for K=256 (9.5e10 pairs/s @32 thr vs 8.3e10 for QB=4)
extern "C" void set_qb(int qb) { g_qb = qb; }

template <int QB>
static void run_top2(const Lib& lb, const u64* Qin, long M, int nth, long LTg, long QC,
                     u32* out_idx, u32* out_dist) {
  long Mp = (M + QB - 1) / QB * QB;
  u64* Q = (u64*)amalloc(sizeof(u64) * Mp * W);
  memcpy(Q, Qin, sizeof(u64) * M * W);
  memset(Q + M * W, 0, sizeof(u64) * (Mp - M) * W);
  QC = std::max<long>(QB, QC / QB * QB);
  long nLT = (lb.G + LTg - 1) / LTg, nQC = (Mp + QC - 1) / QC, ntask = nLT * nQC;
  long Gfull = lb.N / 8; __mmask8 tailm = (__mmask8)((1u << (lb.N % 8)) - 1);
  std::vector<u64> part((size_t)nth * Mp * 2);
#pragma omp parallel num_threads(nth)
  {
    int tid = omp_get_thread_num();
    u64* my = &part[(size_t)tid * Mp * 2];
    for (long i = 0; i < 2 * Mp; i++) my[i] = ~0ull;
#pragma omp for schedule(dynamic, 1) nowait
    for (long t = 0; t < ntask; t++) {
      long ltile = t / nQC, qc = t % nQC;
      long g0 = ltile * LTg, g1 = std::min(lb.G, g0 + LTg);
      long ge = std::min(g1, Gfull);
      long q0 = qc * QC, q1 = std::min(Mp, q0 + QC);
      for (long qq = q0; qq < q1; qq += QB) {
        __m512i b1[QB], b2[QB];
        for (int i = 0; i < QB; i++) { b1[i] = _mm512_set1_epi64(-1); b2[i] = b1[i]; }
        if (ge > g0) top2_mk<QB, false>(Q + qq * W, lb.t, g0, ge, b1, b2, 0xff);
        if (g1 > ge) top2_mk<QB, true>(Q + qq * W, lb.t, ge, g1, b1, b2, tailm);
        for (int i = 0; i < QB; i++) {
          alignas(64) u64 k1[8], k2[8];
          _mm512_store_si512((void*)k1, b1[i]); _mm512_store_si512((void*)k2, b2[i]);
          u64 m1 = my[2 * (qq + i)], m2 = my[2 * (qq + i) + 1];
          for (int j = 0; j < 8; j++) { ins2(m1, m2, k1[j]); ins2(m1, m2, k2[j]); }
          my[2 * (qq + i)] = m1; my[2 * (qq + i) + 1] = m2;
        }
      }
    }
  }
#pragma omp parallel for num_threads(nth) schedule(static)
  for (long i = 0; i < M; i++) {
    u64 m1 = ~0ull, m2 = ~0ull;
    for (int t = 0; t < nth; t++) { ins2(m1, m2, part[((size_t)t * Mp + i) * 2]); ins2(m1, m2, part[((size_t)t * Mp + i) * 2 + 1]); }
    out_idx[2 * i] = (u32)m1; out_dist[2 * i] = (u32)(m1 >> 32);
    out_idx[2 * i + 1] = (u32)m2; out_dist[2 * i + 1] = (u32)(m2 >> 32);  // N==1 -> 0xffffffff
  }
  free(Q);
}

// Q: M x 32 bytes. out_idx/out_dist: M x 2 (top-1, top-2). lt_kb / qc_kb: tile sizes (0 = default).
extern "C" void bf_top2(void* lbp, const uint8_t* Q, long M, int nth, u32* out_idx, u32* out_dist,
                        int lt_kb, int qc_kb) {
  const Lib& lb = *(Lib*)lbp;
  long LTg = (long)(lt_kb > 0 ? lt_kb : 256) * 1024 / (W * 8 * 8);
  long QC = (long)(qc_kb > 0 ? qc_kb : 32) * 1024 / (W * 8);
  const u64* q = (const u64*)Q;
  switch (g_qb) {
    case 2: run_top2<2>(lb, q, M, nth, LTg, QC, out_idx, out_dist); break;
    case 6: run_top2<6>(lb, q, M, nth, LTg, QC, out_idx, out_dist); break;
    case 8: run_top2<8>(lb, q, M, nth, LTg, QC, out_idx, out_dist); break;
    case 4: run_top2<4>(lb, q, M, nth, LTg, QC, out_idx, out_dist); break;
    default: run_top2<8>(lb, q, M, nth, LTg, QC, out_idx, out_dist); break;
  }
}

extern "C" void bf_top2_ref(const uint8_t* Q, long M, const uint8_t* Lb, long N, int nth,
                            u32* out_idx, u32* out_dist) {
  const u64* q = (const u64*)Q; const u64* L = (const u64*)Lb;
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth)
  for (long i = 0; i < M; i++) {
    u64 m1 = ~0ull, m2 = ~0ull;
    for (long l = 0; l < N; l++) {
      u64 d = 0;
      for (int w = 0; w < W; w++) d += __builtin_popcountll(q[i * W + w] ^ L[l * W + w]);
      ins2(m1, m2, (d << 32) | (u64)l);
    }
    out_idx[2 * i] = (u32)m1; out_dist[2 * i] = (u32)(m1 >> 32);
    out_idx[2 * i + 1] = (u32)m2; out_dist[2 * i + 1] = (u32)(m2 >> 32);
  }
}

// ------------------------------------------------------------------ DBoW2-style vocabulary
// nodes: node descriptors (nn x 32 bytes, node 0 = root, unused); child_ptr (nn+1), child (flat
// list of child node ids in DBoW2 order); node_word: word id for leaves, -1 otherwise.
extern "C" void voc_transform(const uint8_t* nodes, const int32_t* child_ptr, const int32_t* child,
                              const int32_t* node_word, const uint8_t* D, long n, int nth, int32_t* out_word) {
  const u64* nd = (const u64*)nodes; const u64* d = (const u64*)D;
#pragma omp parallel for schedule(static) num_threads(nth)
  for (long i = 0; i < n; i++) {
    const u64* x = d + i * W;
    int nid = 0;
    while (node_word[nid] < 0) {
      int best = -1; int bd = 1 << 30;
      for (int c = child_ptr[nid]; c < child_ptr[nid + 1]; c++) {
        const u64* y = nd + (long)child[c] * W;
        int dd = __builtin_popcountll(x[0] ^ y[0]) + __builtin_popcountll(x[1] ^ y[1]) +
                 __builtin_popcountll(x[2] ^ y[2]) + __builtin_popcountll(x[3] ^ y[3]);
        if (dd < bd) { bd = dd; best = child[c]; }
      }
      if (best < 0) break;
      nid = best;
    }
    out_word[i] = node_word[nid];
  }
}

// Inverted-file L1 scoring. Map: word_ptr (nwords+1) -> postings (post_frame, post_val).
// Queries: q_ptr (nq+1) into (q_word, q_val). Output: best map frame (lowest id on ties) and score,
// plus optionally the full score row if all_scores != NULL (nq x nmap).
extern "C" void bow_query(const int64_t* word_ptr, const int32_t* post_frame, const float* post_val, int nmap,
                          const int64_t* q_ptr, const int32_t* q_word, const float* q_val, long nq, int nth,
                          int32_t* out_best, float* out_score, float* all_scores) {
#pragma omp parallel num_threads(nth)
  {
    std::vector<float> s(nmap);
#pragma omp for schedule(dynamic, 4)
    for (long qi = 0; qi < nq; qi++) {
      std::fill(s.begin(), s.end(), 0.f);
      for (long e = q_ptr[qi]; e < q_ptr[qi + 1]; e++) {
        int w = q_word[e]; float v = q_val[e];
        for (long p = word_ptr[w]; p < word_ptr[w + 1]; p++) s[post_frame[p]] += std::min(v, post_val[p]);
      }
      int b = 0; float bs = s[0];
      for (int f = 1; f < nmap; f++) if (s[f] > bs) { bs = s[f]; b = f; }
      out_best[qi] = b; out_score[qi] = bs;
      if (all_scores) memcpy(all_scores + qi * (long)nmap, s.data(), sizeof(float) * nmap);
    }
  }
}
