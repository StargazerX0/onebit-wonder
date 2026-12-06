// Exhaustive binary late interaction (ColBERT-style MaxSim) on the 1-bit tensor core.
//   score(q, d) = sum_{i < 32} max_{j < ntok(d)} popcount(q_i AND d_j)
// Token vectors are 256 bits = [b, ~b] (b = 128 sign bits of the 128-d token embedding), so popcount(q AND d) = 128 - Hamming(b_q, b_d);
// padding slots are all-zero (popcount 0, never the max). One document = one 128-column library tile, two queries (2 x 32 tokens)
// = one 64-row query tile, K = 256 = exactly one wgmma. Epilogue in registers: per-row max over the 128 columns (32 accumulators
// per thread per row + a 4-lane shuffle), sum over the 32 rows of a query (warp shuffle + 2 warps), then exact top-k through
// per-query candidate buffers (same compaction kernel as the engine's top-k). No index, every (query token, doc token) pair is evaluated.
// usage: maxsim doc_codes.bin Ndocs q_codes.bin Nq [k=1000] [batch=Nq] [gpu=0] [reps=3] [ref=ref_binary_top1000.bin refq=200] [check=cpuQ]
//                [out=top.bin] [csv=...] [LG=8]
//   doc_codes.bin: Ndocs x 128 slots x 32 bytes; q_codes.bin: Nq x 32 tokens x 32 bytes. (synthetic test: pass "synth" as doc file.)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <chrono>
#include <algorithm>
#include <omp.h>
#include "../../kernels/bitcore_topk.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define MS_BIAS 8192

struct MsParams {
  const uint8_t* lib;  // Ndocs tiles of 4096 bytes (BGMMA order)
  const uint8_t* qry;  // nQTiles tiles of 2048 bytes (2 queries each)
  unsigned long long* tkBuf; const unsigned long long* tkThr; unsigned int* tkCnt; int tkCap;
  int nDocs, nQ, nQTiles, LG, qSplit, docStart, docCount;
};
__global__ void __launch_bounds__(128, 1) ms_kernel(MsParams p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x / p.qSplit, part = blockIdx.x % p.qSplit;
  const int d0 = p.docStart + g * p.LG, nT = min(p.LG, p.docStart + p.docCount - d0);
  const int qBeg = (int)((long)p.nQTiles * part / p.qSplit), qEnd = (int)((long)p.nQTiles * (part + 1) / p.qSplit);
  const uint32_t smLib = (uint32_t)__cvta_generic_to_shared(sm), smQ = smLib + p.LG * 4096, smBar = smQ + 2 * 2048;
  int* part_ = (int*)(sm + p.LG * 4096 + 2 * 2048 + 64);  // [LG][4 warps] partial sums
  if (tid == 0) { bc_mbar_init(smBar); bc_mbar_init(smBar + 8); bc_mbar_init(smBar + 16); }
  __syncthreads();
  if (tid == 0) { bc_tma_load(smLib, p.lib + (size_t)d0 * 4096, nT * 4096, smBar); if (qEnd > qBeg) bc_tma_load(smQ, p.qry + (size_t)qBeg * 2048, 2048, smBar + 8); }
  bc_mbar_wait(smBar, 0);
  int d[64];
  for (int j = qBeg; j < qEnd; j++) {
    const int jj = j - qBeg, buf = jj & 1;
    if (tid == 0 && j + 1 < qEnd) bc_tma_load(smQ + (buf ^ 1) * 2048, p.qry + (size_t)(j + 1) * 2048, 2048, smBar + 8 + 8 * (buf ^ 1));
    bc_mbar_wait(smBar + 8 + 8 * buf, (jj >> 1) & 1);
    const uint64_t dq = wgmma_desc(smQ + buf * 2048, 128, 256);
    for (int t = 0; t < nT; t++) {
      wgmma_fence(); wgmma_b1_n128_init(d, dq, wgmma_desc(smLib + t * 4096, 128, 256)); wgmma_commit(); wgmma_wait0();
      int m0 = d[0], m1 = d[2];
#pragma unroll
      for (int i = 0; i < 64; i += 4) { m0 = max(m0, max(d[i], d[i + 1])); m1 = max(m1, max(d[i + 2], d[i + 3])); }
      m0 = max(m0, __shfl_xor_sync(0xffffffff, m0, 1)); m0 = max(m0, __shfl_xor_sync(0xffffffff, m0, 2));  // row max over all 128 columns
      m1 = max(m1, __shfl_xor_sync(0xffffffff, m1, 1)); m1 = max(m1, __shfl_xor_sync(0xffffffff, m1, 2));
      int s = m0 + m1;                                                                                  // rows r0 and r0+8
      s += __shfl_xor_sync(0xffffffff, s, 4); s += __shfl_xor_sync(0xffffffff, s, 8); s += __shfl_xor_sync(0xffffffff, s, 16);  // 16 rows of this warp
      if (lane == 0) part_[t * 4 + warp] = s;
    }
    __syncthreads();
    if (tid < 2 * nT) {  // one thread per (doc, query of this tile)
      const int t = tid >> 1, qi = tid & 1; const int q = j * 2 + qi;
      if (q < p.nQ) {
        const int score = part_[t * 4 + 2 * qi] + part_[t * 4 + 2 * qi + 1];
        const unsigned long long key = ((unsigned long long)(uint32_t)(MS_BIAS - score) << 32) | (uint32_t)(d0 + t);
        if (key < p.tkThr[q]) { unsigned int s = atomicAdd(&p.tkCnt[q], 1u); if (s < (unsigned)p.tkCap) p.tkBuf[(size_t)q * p.tkCap + s] = key; }
      }
    }
    __syncthreads();
  }
}
// exact top-k over all docs; result in d_buf[q*cap + i], i<k: key = (MS_BIAS - score)<<32 | doc, ascending (best first, ties -> lower doc)
static unsigned ms_topk(MsParams p, int k, int cap, unsigned long long* d_buf, unsigned long long* d_thr, unsigned int* d_cnt, int* d_ra, unsigned int* d_ovf) {
  p.tkBuf = d_buf; p.tkThr = d_thr; p.tkCnt = d_cnt; p.tkCap = cap;
  CK(cudaMemset(d_thr, 0xFF, (size_t)p.nQ * 8)); CK(cudaMemset(d_cnt, 0, (size_t)p.nQ * 4)); CK(cudaMemset(d_ovf, 0, 4));
  const size_t smem = (size_t)p.LG * 4096 + 2 * 2048 + 64 + p.LG * 16;
  CK(cudaFuncSetAttribute(ms_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  CK(cudaFuncSetAttribute(bc_topk_compact, cudaFuncAttributeMaxDynamicSharedMemorySize, cap * 8));
  int start = 0, n = std::max(p.LG, cap / 2 / p.LG * p.LG);
  while (start < p.nDocs) {
    n = std::min(n, p.nDocs - start); p.docStart = start; p.docCount = n;
    const int groups = (n + p.LG - 1) / p.LG; p.qSplit = std::max(1, std::min(p.nQTiles, 2112 / groups));
    ms_kernel<<<groups * p.qSplit, 128, smem>>>(p); CK(cudaGetLastError());
    bc_topk_compact<<<(unsigned)p.nQ, cap >= 1024 ? 512 : 256, cap * 8>>>(d_buf, d_cnt, d_ra, d_thr, k, cap, d_ovf);
    start += n; n = 3 * start / p.LG * p.LG;
  }
  unsigned ovf = 0; CK(cudaMemcpy(&ovf, d_ovf, 4, cudaMemcpyDeviceToHost)); return ovf;
}
static int cpu_score(const uint8_t* q, const uint8_t* dcode) {  // q: 32 x 32 bytes; dcode: 128 x 32 bytes
  int s = 0; for (int i = 0; i < 32; i++) { int m = 0; for (int j = 0; j < 128; j++) m = std::max(m, bc::and_popcnt(q + i * 32, dcode + j * 32, 32)); s += m; } return s;
}
int main(int argc, char** argv) {
  if (argc < 5) { printf("usage: %s doc_codes.bin|synth Ndocs q_codes.bin|synth Nq [k=..] [batch=..] [gpu=..] [reps=..] [ref=.. refq=..] [check=nq] [out=..] [csv=..] [LG=8]\n", argv[0]); return 1; }
  const long N = atol(argv[2]); const int Q = atoi(argv[4]);
  std::map<std::string, std::string> A; for (int i = 5; i < argc; i++) { std::string s = argv[i]; size_t e = s.find('='); if (e != std::string::npos) A[s.substr(0, e)] = s.substr(e + 1); }
  auto arg = [&](const char* k, const char* d) { return A.count(k) ? A[k] : std::string(d); };
  const int k = atoi(arg("k", "1000").c_str()), reps = atoi(arg("reps", "3").c_str()), LG = atoi(arg("LG", "8").c_str()); int batch = atoi(arg("batch", "0").c_str()); if (batch <= 0 || batch > Q) batch = Q;
  CK(cudaSetDevice(atoi(arg("gpu", "0").c_str())));
  std::vector<uint8_t> dc((size_t)N * 4096), qc((size_t)Q * 1024);
  if (std::string(argv[1]) == "synth") {  // random docs with random lengths; queries are noisy copies of doc tokens so that scores spread out
#pragma omp parallel
    { uint64_t s = 1234567 + 7919 * omp_get_thread_num(); auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
#pragma omp for schedule(static)
      for (long dd = 0; dd < N; dd++) { int nt = 1 + rnd() % 128; if (dd % 97 == 0) nt = 128; for (int j = 0; j < 128; j++) { uint8_t* v = &dc[(size_t)dd * 4096 + j * 32];
        if (j < nt) { uint64_t a = rnd(), b = rnd(); if (dd % 5 == 0 && j > 0) { memcpy(v, v - 32, 32); a = 0; memcpy(&a, v, 8); a ^= 1ull << (rnd() % 64); memcpy(v, &a, 8); memcpy(&a, v, 8); memcpy(&b, v + 8, 8); } memcpy(v, &a, 8); memcpy(v + 8, &b, 8); a = ~a; b = ~b; memcpy(v + 16, &a, 8); memcpy(v + 24, &b, 8); } else memset(v, 0, 32); } }
#pragma omp for schedule(static)
      for (int q = 0; q < Q; q++) { long src = rnd() % N; for (int i = 0; i < 32; i++) { uint8_t* v = &qc[(size_t)q * 1024 + i * 32]; uint64_t a = rnd(), b = rnd();
        if (i < 20) { const uint8_t* dv = &dc[(size_t)src * 4096 + (i % 128) * 32]; uint64_t z; memcpy(&z, dv + 16, 8); if (z | dv[0]) { memcpy(&a, dv, 8); memcpy(&b, dv + 8, 8); a ^= (rnd() & rnd() & rnd()); } }
        memcpy(v, &a, 8); memcpy(v + 8, &b, 8); a = ~a; b = ~b; memcpy(v + 16, &a, 8); memcpy(v + 24, &b, 8); } } }
  } else {
    FILE* f = fopen(argv[1], "rb"); if (!f || fread(dc.data(), 1, dc.size(), f) != dc.size()) { fprintf(stderr, "doc read failed\n"); return 1; } fclose(f);
    f = fopen(argv[3], "rb"); if (!f || fread(qc.data(), 1, qc.size(), f) != qc.size()) { fprintf(stderr, "query read failed\n"); return 1; } fclose(f);
  }
  double tp = now();
  std::vector<uint8_t> Lt, Qt; bc::pack_tiles(dc.data(), N * 128, 32, 32, 1, 128, Lt); bc::pack_tiles(qc.data(), (long)Q * 32, 32, 32, 1, 64, Qt);
  uint8_t *dL, *dQ; CK(cudaMalloc(&dL, Lt.size())); CK(cudaMemcpy(dL, Lt.data(), Lt.size(), cudaMemcpyHostToDevice)); std::vector<uint8_t>().swap(Lt);
  CK(cudaMalloc(&dQ, Qt.size() + 4096)); CK(cudaMemcpy(dQ, Qt.data(), Qt.size(), cudaMemcpyHostToDevice));
  const int cap = bc_topk_cap(k); unsigned long long *d_buf, *d_thr; unsigned int *d_cnt, *d_ovf; int* d_ra;
  CK(cudaMalloc(&d_buf, (size_t)batch * cap * 8)); CK(cudaMalloc(&d_thr, (size_t)batch * 8)); CK(cudaMalloc(&d_cnt, (size_t)batch * 4)); CK(cudaMalloc(&d_ovf, 4)); CK(cudaMalloc(&d_ra, (size_t)batch * 4));
  CK(cudaDeviceSynchronize());
  printf("maxsim: %ld docs (%.1f GB of codes on GPU), %d queries, batch %d, k=%d cap=%d LG=%d | pack+upload %.1f s (no index)\n", N, N * 4096.0 / 1e9, Q, batch, k, cap, LG, now() - tp);
  MsParams p{}; p.lib = dL; p.nDocs = (int)N; p.LG = LG;
  std::vector<unsigned long long> res((size_t)Q * k); std::vector<unsigned long long> tmp((size_t)batch * cap); double best = 1e30; unsigned ovfTot = 0;
  for (int r = 0; r <= reps; r++) { CK(cudaDeviceSynchronize()); double t0 = now(); ovfTot = 0;
    for (int b0 = 0; b0 < Q; b0 += batch) { const int nq = std::min(batch, Q - b0);
      p.qry = dQ + (size_t)(b0 / 2) * 2048; p.nQ = nq; p.nQTiles = (nq + 1) / 2;   // batch must be even
      ovfTot += ms_topk(p, k, cap, d_buf, d_thr, d_cnt, d_ra, d_ovf);
      CK(cudaMemcpy(tmp.data(), d_buf, (size_t)nq * cap * 8, cudaMemcpyDeviceToHost));
      for (int q = 0; q < nq; q++) memcpy(&res[(size_t)(b0 + q) * k], &tmp[(size_t)q * cap], (size_t)k * 8); }
    const double sec = now() - t0; if (r) best = std::min(best, sec); }
  const double tokpairs = (double)Q * N * 32 * 128;
  printf("binary MaxSim exhaustive top-%d: %.2f ms for %d queries -> %.1f queries/s, %.3e query-doc scores/s, %.3e token-pair comparisons/s (%.3e bit-MAC/s), overflowed queries=%u\n",
         k, best * 1e3, Q, Q / best, (double)Q * N / best, tokpairs / best, tokpairs * 256 / best, ovfTot);
  bool ok = ovfTot == 0;
  if (A.count("check")) {  // CPU brute force for the first nq queries: full ranking by (score desc, doc asc), compare top-k element-exactly
    const int nq = std::min(Q, atoi(A["check"].c_str())); long bad = 0;
    for (int q = 0; q < nq; q++) { std::vector<unsigned long long> keys(N);
#pragma omp parallel for schedule(static)
      for (long dd = 0; dd < N; dd++) keys[dd] = ((unsigned long long)(uint32_t)(MS_BIAS - cpu_score(&qc[(size_t)q * 1024], &dc[(size_t)dd * 4096])) << 32) | (uint32_t)dd;
      const int kk = (int)std::min<long>(k, N); std::partial_sort(keys.begin(), keys.begin() + kk, keys.end());
      for (int i = 0; i < kk; i++) if (keys[i] != res[(size_t)q * k + i]) bad++; }
    printf("  check vs CPU brute force: %d queries x top-%d, %ld mismatches -> %s\n", nq, k, bad, bad ? "FAIL" : "EXACT"); ok = ok && bad == 0;
  }
  if (A.count("ref")) {  // reference file: nq x 1000 x (int32 doc, int32 score)
    const int nq = std::min(Q, atoi(arg("refq", "200").c_str())); std::vector<int> ref((size_t)nq * 2000); FILE* f = fopen(A["ref"].c_str(), "rb");
    if (!f || fread(ref.data(), 4, ref.size(), f) != ref.size()) { fprintf(stderr, "ref read failed\n"); return 1; } fclose(f); long bad = 0, badScore = 0; const int kk = std::min(k, 1000);
    for (int q = 0; q < nq; q++) for (int i = 0; i < kk; i++) { const unsigned long long key = res[(size_t)q * k + i]; const int doc = (int)(uint32_t)key, sc = MS_BIAS - (int)(key >> 32);
      if (sc != ref[((size_t)q * 1000 + i) * 2 + 1]) badScore++; if (doc != ref[((size_t)q * 1000 + i) * 2]) bad++; }
    printf("  check vs reference file: %d queries x top-%d: %ld doc mismatches, %ld score mismatches -> %s\n", nq, kk, bad, badScore, bad || badScore ? "FAIL" : "EXACT"); ok = ok && !bad && !badScore;
  }
  if (A.count("out")) { FILE* f = fopen(A["out"].c_str(), "wb"); std::vector<int> o((size_t)Q * k * 2); for (size_t i = 0; i < res.size(); i++) { o[2 * i] = (int)(uint32_t)res[i]; o[2 * i + 1] = MS_BIAS - (int)(res[i] >> 32); } fwrite(o.data(), 4, o.size(), f); fclose(f); }
  if (A.count("csv")) { FILE* f = fopen(A["csv"].c_str(), "a"); fprintf(f, "%s,%ld,%d,%d,%d,%.3f,%.2f,%.4e,%u,%d\n", argv[1], N, Q, batch, k, best * 1e3, Q / best, tokpairs * 256 / best, ovfTot, ok ? 1 : 0); fclose(f); }
  return ok ? 0 : 1;
}
