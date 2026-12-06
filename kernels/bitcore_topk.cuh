// Exact Hamming top-k on top of the bitcore engine (no index, exhaustive).
// The engine keeps one candidate buffer per query. A query emits every library vector whose (|l| - 2c) is <= its current
// k-th best value; the library groups are visited in a scattered order in rounds of geometrically growing size, and after
// every round a per-query bitonic sort keeps the best k and tightens the bound. Expected emissions per round ~ 3k per query.
// Result: buf[q*cap + i], i < k: keys sorted ascending, key = (|l| - 2c + BIAS) << 32 | l ; Hamming = |q| + (key>>32) - BIAS.
// Ties are broken towards the lower library index, so the result is deterministic and equal to a CPU sort by (Hamming, index).
// If a buffer overflows (only seen with huge blocks of identical vectors) the function reports it; retry with a larger cap.
#pragma once
#include "bitcore.cuh"
#include <ctime>
#include <cstdlib>
__global__ void bc_topk_compact(unsigned long long* buf, unsigned int* cnt, int* ra, unsigned long long* thr, int k, int cap, unsigned int* overflow) {
  extern __shared__ unsigned long long s[];
  const int q = blockIdx.x; unsigned int c = cnt[q];
  if (c > (unsigned)cap) { if (threadIdx.x == 0) atomicAdd(overflow, 1u); c = cap; }
  int m = 2; while (m < (int)c) m <<= 1;
  for (int i = threadIdx.x; i < m; i += blockDim.x) s[i] = i < (int)c ? buf[(size_t)q * cap + i] : ~0ull;
  __syncthreads();
  for (int size = 2; size <= m; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < m; i += blockDim.x) {
        int j = i ^ stride;
        if (j > i) { bool asc = (i & size) == 0; unsigned long long a = s[i], b = s[j]; if ((a > b) == asc) { s[i] = b; s[j] = a; } }
      }
      __syncthreads();
    }
  const int keep = min((int)c, k);
  for (int i = threadIdx.x; i < keep; i += blockDim.x) buf[(size_t)q * cap + i] = s[i];
  if (threadIdx.x == 0) { cnt[q] = keep; if ((int)c >= k) { ra[q] = -((int)(s[k - 1] >> 32) - BC_KEY_BIAS); thr[q] = s[k - 1]; } }
}
inline int bc_topk_cap(int k) { int cap = k > 64 ? 2048 : 1024; while (cap < 8 * k) cap <<= 1; return cap; }  // small k: relatively more variance in a round, keep extra headroom
// p: lib/qry/libPop/tileBmin/sizes filled in; d_ra: nQTiles*64 ints (scratch); d_buf: nQ*cap u64;
// d_thr: nQ u64 (per-query bound = current k-th best key); d_cnt: nQ u32; d_ovf: 1 u32.
// returns the number of queries that overflowed their buffer (0 = result is exact)
inline unsigned int bc_topk(BcParams p, int k, int cap, unsigned long long* d_buf, unsigned long long* d_thr, unsigned int* d_cnt, int* d_ra, unsigned int* d_ovf, int W = 1,
                            const int* qpop = nullptr, int radius = -1, int startGroups = 0) {
  // optional radius search: qpop (host, nQ popcounts) + radius R => only neighbours with Hamming <= R are ever candidates
  // (exact top-k among those; queries with fewer than k such neighbours return ~0 keys in the missing slots).
  p.qRa = d_ra; p.tkThr = d_thr; if (!qpop) cudaMemset(d_thr, 0xFF, p.nQ * 8); p.tkBuf = d_buf; p.tkCnt = d_cnt; p.tkCap = cap; p.alpha = 2; p.beta = 1; p.subsample = 0;
  {  // ra = -inf for real queries (everything passes), +inf for padding rows
    static std::vector<int> init; init.assign((size_t)p.nQTiles * 64, 1 << 30); for (long q = 0; q < p.nQ; q++) init[q] = qpop ? qpop[q] - radius : -(1 << 20);
    if (qpop) { static std::vector<unsigned long long> t; t.resize(p.nQ); for (long q = 0; q < p.nQ; q++) t[q] = (unsigned long long)(uint32_t)(radius - qpop[q] + BC_KEY_BIAS + 1) << 32; cudaMemcpy(d_thr, t.data(), (size_t)p.nQ * 8, cudaMemcpyHostToDevice); }
    cudaMemcpy(d_ra, init.data(), init.size() * 4, cudaMemcpyHostToDevice);
  }
  cudaMemset(d_cnt, 0, p.nQ * 4); cudaMemset(d_ovf, 0, 4);
  const int G = (p.nLibTiles + p.LG - 1) / p.LG; const int perGroup = p.LG * 128;
  static const int envStart = getenv("BC_TK_START") ? atoi(getenv("BC_TK_START")) : 0, envGrow = getenv("BC_TK_GROW") ? atoi(getenv("BC_TK_GROW")) : 0; static const bool envProf = getenv("BC_TK_PROF"); static const int envSplit = getenv("BC_TK_SPLIT") ? atoi(getenv("BC_TK_SPLIT")) : 0;
  int start = 0, n = startGroups ? startGroups : envStart ? envStart : std::max(1, (cap / 2) / perGroup);
  const int cthreads = cap >= 1024 ? 512 : 256;
  cudaFuncSetAttribute(bc_topk_compact, cudaFuncAttributeMaxDynamicSharedMemorySize, cap * 8);
  while (start < G) {
    n = std::min(n, G - start);
    p.grpStart = start; p.grpCount = n;
    { int target = envSplit ? envSplit : 1024; p.qSplit = std::max(1, std::min(p.nQTiles, target / n)); }  // keep >= ~1000 CTAs busy in the small early rounds
    if (W == 1) bc_launch<BC_TOPK>(p, 1); else bc_launch<BC_TOPK>(p, W);
    bc_topk_compact<<<(unsigned)p.nQ, cthreads, cap * 8>>>(d_buf, d_cnt, d_ra, d_thr, k, cap, d_ovf);
    if (envProf) { static double t0 = 0; cudaDeviceSynchronize(); timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); double t = ts.tv_sec + ts.tv_nsec * 1e-9; fprintf(stderr, "  round start=%d n=%d  dt=%.2f ms\n", start, n, (t - t0) * 1e3); t0 = t; }
    start += n; n = (envGrow ? envGrow : 3) * start;
  }
  unsigned int ovf = 0; cudaMemcpy(&ovf, d_ovf, 4, cudaMemcpyDeviceToHost);
  return ovf;
}
