// bitcore: exact binary similarity engine on the H100 1-bit tensor core (wgmma b1 and.popc = BGMMA).
//   C[q][l] = popcount(Q_q AND L_l), never written to global memory (except MODE_DENSE):
//   a fused register epilogue reduces every 64x128 accumulator tile to a per-row max (1 CUDA-core op / pair),
//   and only rows whose max can beat a bound take the slow path (exact check, atomics).
// CTA = W warpgroups (default 4, 512 threads), one CTA per SM. A CTA keeps LG library tiles resident in smem
// (TMA bulk copy, data pre-stored in BGMMA core-matrix order) and streams query tiles through a 2-deep TMA ring.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "wgmma_b1_gen.h"
#include "bitcore_pack.h"

struct BcHit { uint32_t q, l; int32_t c; uint32_t pad; };
enum { BC_NONE = 0, BC_DENSE = 1, BC_TOP1 = 2, BC_THRESH = 3, BC_TOPK = 4 };
#define BC_KEY_BIAS (1 << 20)
struct BcParams {
  const uint8_t* lib;        // nLibTiles tiles, kc*4096 bytes each (BGMMA order)
  const uint8_t* qry;        // nQTiles tiles, kc*2048 bytes each
  const uint16_t* libPop;    // |l| per library vector, nLibTiles*128 entries, padding = 0xFFFF
  const int* tileBmin;       // per library tile: min |l| over real vectors
  const int* qRa;            // BC_THRESH: per query row (nQTiles*64): beta*|q| - gamma ; padding rows = 1<<30
  unsigned long long* best;  // BC_TOP1: per query row key = (2c-|l|+BIAS)<<32 | ~l  (max = min Hamming, ties -> lowest l)
  BcHit* out; unsigned long long* outCount; unsigned long long outCap;  // BC_THRESH: hits with c*alpha >= beta*(|q|+|l|) - gamma
  int* dense;                // BC_DENSE: nQ x nLib s32, row-major
  long nLib, nQ;
  int nLibTiles, nQTiles, kc, LG;
  int alpha, beta;
  int triangular;            // BC_THRESH self-join: only emit q < l
  int groupMul, nGroups;     // set by bc_launch (multiplier coprime with the number of library groups)
  int qSplit;                // > 1: each library group is handled by qSplit CTAs, each taking a slice of the query tiles (small scans with many queries)
  int grpStart, grpCount;    // grpCount > 0: scan only library groups perm(grpStart .. grpStart+grpCount) (used by the exact top-k driver)
  unsigned long long* tkBuf; const unsigned long long* tkThr; unsigned int* tkCnt; int tkCap;  // BC_TOPK: per-query candidate buffers, key = (|l| - 2c + BIAS) << 32 | l
  int subsample;             // >1: scan only a pseudo-random 1/subsample of the library groups (NOT exhaustive; used for optional candidate passes)
  long libIdx0;              // global index of the first library vector of this launch (chunked scans); lib/libPop/tileBmin/nLib are chunk-relative
};

__device__ __forceinline__ void bc_mbar_init(uint32_t a) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void bc_tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bc_mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

template <int MODE, bool PIPE>
__global__ void __launch_bounds__(512, 1) bc_kernel(BcParams p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int W = blockDim.x >> 7;
  const uint32_t libTileBytes = p.kc * 4096, qTileBytes = p.kc * 2048;
  // CTA -> library group through a multiplicative permutation: the library is stored sorted by popcount, and scanning it in
  // that order makes top-1 bounds improve monotonically (slow path all the time). A scattered order converges after a few %.
  const int qs_ = p.qSplit > 1 ? p.qSplit : 1, qpart_ = blockIdx.x % qs_;
  const int t0 = (int)(((unsigned long long)(p.grpStart + blockIdx.x / qs_) * (unsigned long long)p.groupMul) % (unsigned long long)p.nGroups) * p.LG;
  const int nT = min(p.LG, p.nLibTiles - t0);
  const uint32_t smLib = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t smQ = smLib + p.LG * libTileBytes;
  const uint32_t smBar = smQ + 2 * qTileBytes;
  int qEnd = p.nQTiles;
  if (p.triangular) qEnd = (int)min((long)qEnd, (p.libIdx0 + ((long)(t0 + nT)) * 128 + 63) / 64);
  const int qBeg = (int)((long)qEnd * qpart_ / qs_); qEnd = (int)((long)qEnd * (qpart_ + 1) / qs_);
  if (tid == 0) { bc_mbar_init(smBar); bc_mbar_init(smBar + 8); bc_mbar_init(smBar + 16); }
  __syncthreads();
  if (tid == 0) {
    bc_tma_load(smLib, p.lib + (size_t)t0 * libTileBytes, nT * libTileBytes, smBar);
    if (qEnd > qBeg) bc_tma_load(smQ, p.qry + (size_t)qBeg * qTileBytes, qTileBytes, smBar + 8);
  }
  bc_mbar_wait(smBar, 0);
  int dA[64], dB[64];
  int sink = 0;
  for (int j = qBeg; j < qEnd; j++) {
    const int jj = j - qBeg, buf = jj & 1;
    if (tid == 0 && j + 1 < qEnd)
      bc_tma_load(smQ + (buf ^ 1) * qTileBytes, p.qry + (size_t)(j + 1) * qTileBytes, qTileBytes, smBar + 8 + 8 * (buf ^ 1));
    bc_mbar_wait(smBar + 8 + 8 * buf, (jj >> 1) & 1);
    const long r0 = (long)j * 64 + 16 * warp + (lane >> 2), r1 = r0 + 8;
    unsigned long long bk0 = ~0ull, bk1 = ~0ull;
    int ra0 = 1 << 30, ra1 = 1 << 30;
    if (MODE == BC_TOP1) { if (r0 < p.nQ) bk0 = p.best[r0]; if (r1 < p.nQ) bk1 = p.best[r1]; }
    if (MODE == BC_THRESH || MODE == BC_TOPK) { ra0 = p.qRa[r0]; ra1 = p.qRa[r1]; }
    const uint32_t qAddr = smQ + buf * qTileBytes;
    auto issue = [&](int* d, int t) __attribute__((always_inline)) {
      const uint32_t lAddr = smLib + t * libTileBytes;
      wgmma_fence();
      wgmma_b1_n128_init(d, wgmma_desc(qAddr, 128, 256), wgmma_desc(lAddr, 128, 256));
      for (int q = 1; q < p.kc; q++) wgmma_b1_n128(d, wgmma_desc(qAddr + q * 2048, 128, 256), wgmma_desc(lAddr + q * 4096, 128, 256));
      wgmma_commit();
    };
    auto epi = [&](int* d, int t) __attribute__((always_inline)) {
      // ---------------- fused epilogue ----------------
      if (MODE == BC_NONE) { sink ^= d[0]; return; }
      const long lb = (long)(t0 + t) * 128;
      bool slow0 = true, slow1 = true;
      int bmin = 0;
      if (MODE == BC_TOP1 || MODE == BC_THRESH || MODE == BC_TOPK) {
        int m0 = d[0], m1 = d[2];
#pragma unroll
        for (int i = 0; i < 64; i += 4) { m0 = max(m0, max(d[i], d[i + 1])); m1 = max(m1, max(d[i + 2], d[i + 3])); }
        bmin = p.tileBmin[t0 + t];
        if (MODE == BC_TOP1) {
          const unsigned long long lo = 0xFFFFFFFFu - (uint32_t)(p.libIdx0 + lb);
          slow0 = (((unsigned long long)(uint32_t)(2 * m0 - bmin + BC_KEY_BIAS) << 32) | lo) > bk0;
          slow1 = (((unsigned long long)(uint32_t)(2 * m1 - bmin + BC_KEY_BIAS) << 32) | lo) > bk1;
        } else {
          slow0 = (long)m0 * p.alpha >= (long)ra0 + (long)p.beta * bmin;
          slow1 = (long)m1 * p.alpha >= (long)ra1 + (long)p.beta * bmin;
        }
      }
      if (slow0 | slow1) {
#pragma unroll
        for (int rs = 0; rs < 2; rs++) {  // fully unrolled: d[] must only ever be indexed with constants (else it leaves registers)
          if (!(rs ? slow1 : slow0)) continue;
          const long qrow = rs ? r1 : r0;
          if (qrow >= p.nQ) continue;
          unsigned long long kb = 0;
#pragma unroll
          for (int ii = 0; ii < 32; ii++) {
            const int i = (ii >> 1) * 4 + rs * 2 + (ii & 1);
            const long l = lb + 8 * (i >> 2) + 2 * (lane & 3) + (i & 1);
            if (l >= p.nLib) continue;
            const long lg = p.libIdx0 + l;  // global library index
            const int c = d[i];
            if (MODE == BC_DENSE) p.dense[qrow * p.nLib + l] = c;
            if (MODE == BC_TOP1) {
              unsigned long long k = ((unsigned long long)(uint32_t)(2 * c - (int)p.libPop[l] + BC_KEY_BIAS) << 32) | (0xFFFFFFFFu - (uint32_t)lg);
              kb = max(kb, k);
            }
            if (MODE == BC_TOPK) {
              const int pl = p.libPop[l];
              if (2 * c >= (rs ? ra1 : ra0) + pl) {
                const unsigned long long key = ((unsigned long long)(uint32_t)(pl - 2 * c + BC_KEY_BIAS) << 32) | (uint32_t)lg;
                if (key < p.tkThr[qrow]) {  // lexicographic (distance, index): ties never flood the buffer
                  unsigned int s = atomicAdd(&p.tkCnt[qrow], 1u);
                  if (s < (unsigned)p.tkCap) p.tkBuf[qrow * p.tkCap + s] = key;
                }
              }
            }
            if (MODE == BC_THRESH) {
              if ((long)c * p.alpha >= (long)(rs ? ra1 : ra0) + (long)p.beta * p.libPop[l] && !(p.triangular && qrow >= lg)) {
                unsigned long long s = atomicAdd(p.outCount, 1ull);
                if (s < p.outCap) { BcHit h; h.q = (uint32_t)qrow; h.l = (uint32_t)lg; h.c = c; h.pad = 0; p.out[s] = h; }
              }
            }
          }
          if (MODE == BC_TOP1) {
            unsigned long long& bk = rs ? bk1 : bk0;
            if (kb > bk) { unsigned long long old = atomicMax(&p.best[qrow], kb); bk = max(old, kb); }
          }
        }
      }
    };
    if (!PIPE) {
      for (int t = wg; t < nT; t += W) { issue(dA, t); wgmma_wait0(); epi(dA, t); }
    } else if (wg < nT) {  // 2-deep software pipeline: tensor core works on tile t+W while CUDA cores reduce tile t
      int t = wg;
      issue(dA, t);
      while (true) {
        if (t + W >= nT) { wgmma_wait0(); epi(dA, t); break; }
        issue(dB, t + W); wgmma_wait1(); epi(dA, t); t += W;
        if (t + W >= nT) { wgmma_wait0(); epi(dB, t); break; }
        issue(dA, t + W); wgmma_wait1(); epi(dB, t); t += W;
      }
    }
    __syncthreads();
  }
  if (MODE == BC_NONE && sink == 0x7fffffff && p.dense) p.dense[0] = sink;
}

template <int MODE, bool PIPE = false>
inline cudaError_t bc_launch(const BcParams& p, int W = 4, cudaStream_t stream = 0) {
  size_t smem = (size_t)p.LG * p.kc * 4096 + 2 * (size_t)p.kc * 2048 + 64;
  cudaFuncSetAttribute(bc_kernel<MODE, PIPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  int grid = (p.nLibTiles + p.LG - 1) / p.LG;
  BcParams q = p;
  long mul = (long)(grid * 0.6180339887) | 1; if (mul < 1) mul = 1;
  auto gcd = [](long a, long b) { while (b) { long t = a % b; a = b; b = t; } return a; };
  while (gcd(mul, grid) != 1) mul += 2;
  q.groupMul = (int)(mul % grid); if (grid == 1) q.groupMul = 1;
  q.nGroups = grid;
  if (p.subsample > 1) grid = (grid + p.subsample - 1) / p.subsample;
  if (p.grpCount > 0) grid = p.grpCount; else q.grpStart = 0;
  if (p.qSplit > 1) grid *= p.qSplit;
  bc_kernel<MODE, PIPE><<<grid, 128 * W, smem, stream>>>(q);
  return cudaGetLastError();
}
