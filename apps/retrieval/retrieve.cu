// Binary-vector retrieval. Sign-binarize float embeddings -> exact Hamming top-k' on the 1-bit tensor core
// (exhaustive, no index) -> re-rank the k' candidates with the original float vectors (inner product) -> top-10.
// usage: retrieve base.f32 N D queries.f32 Q gt.i32 [gpu=0] [csv=...] [batch=Q] [kprimes=10,20,50,...] [reps=3]
//   gt.i32: Q x 100 exact float top-100 ids. QPS is end-to-end per batch: query upload + binarization + top-k' scan +
//   float re-rank + result download. "Index build" = binarize + popcount-sort + pack (reported separately).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <omp.h>
#include "../../kernels/bitcore_topk.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }

// query floats -> sign bits, written straight into BGMMA query-tile order; one thread per (query, 64-bit word)
__global__ void k_binarize_q(const float* qf, int Q, int D, int kc, uint8_t* qt) {
  long id = (long)blockIdx.x * blockDim.x + threadIdx.x; int q = id / (kc * 4), w = id % (kc * 4); if (q >= Q) return;
  uint64_t bits = 0; for (int b = 0; b < 64; b++) { int dnum = w * 64 + b; if (dnum < D && qf[(size_t)q * D + dnum] > 0.f) bits |= 1ull << b; }
  int piece = w >> 1;
  uint64_t* dst = (uint64_t*)(qt + (size_t)(q >> 6) * kc * 2048 + (piece >> 1) * 2048 + ((q & 63) >> 3) * 256 + (piece & 1) * 128 + (q & 7) * 16 + (w & 1) * 8);
  *dst = bits;
}
// re-rank: one CTA per query, one warp per candidate (coalesced reads of the candidate's float row), then top-R by R argmax rounds
__global__ void k_rerank(const float* base, const float* qf, int D, const unsigned long long* buf, int cap, int kp, const uint32_t* perm, int R, int* out, int binaryOnly) {
  extern __shared__ float smr[];  // [kp scores][blockDim local max][blockDim local arg]
  const int q = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  float* sc = smr; float* lm = smr + kp; int* la = (int*)(lm + blockDim.x);
  if (binaryOnly) { if (threadIdx.x < R) out[q * R + threadIdx.x] = perm[(uint32_t)buf[(size_t)q * cap + threadIdx.x]]; return; }
  for (int c = warp; c < kp; c += nw) {
    const float* row = base + (size_t)perm[(uint32_t)buf[(size_t)q * cap + c]] * D; const float* qr = qf + (size_t)q * D; float s = 0;
    for (int j = lane; j < D; j += 32) s += row[j] * qr[j];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) sc[c] = s;
  }
  __syncthreads();
  for (int r = 0; r < R; r++) {
    float best = -1e30f; int arg = -1;
    for (int c = threadIdx.x; c < kp; c += blockDim.x) if (sc[c] > best) { best = sc[c]; arg = c; }
    lm[threadIdx.x] = best; la[threadIdx.x] = arg; __syncthreads();
    if (threadIdx.x == 0) { float b = -1e30f; int a = -1; for (int t = 0; t < blockDim.x; t++) if (lm[t] > b || (lm[t] == b && la[t] >= 0 && (a < 0 || la[t] < a))) { b = lm[t]; a = la[t]; }
      out[q * R + r] = a >= 0 ? (int)perm[(uint32_t)buf[(size_t)q * cap + a]] : -1; if (a >= 0) sc[a] = -1e30f; }
    __syncthreads();
  }
}
int main(int argc, char** argv) {
  if (argc < 7) { printf("usage: %s base.f32 N D queries.f32 Q gt.i32 [key=value...]\n", argv[0]); return 1; }
  long N = atol(argv[2]); int D = atoi(argv[3]); int Q = atoi(argv[5]);
  std::map<std::string, std::string> A; for (int i = 7; i < argc; i++) { std::string s = argv[i]; size_t e = s.find('='); if (e != std::string::npos) A[s.substr(0, e)] = s.substr(e + 1); }
  auto arg = [&](const char* k, const char* d) { return A.count(k) ? A[k] : std::string(d); };
  CK(cudaSetDevice(atoi(arg("gpu", "0").c_str()))); int batch = atoi(arg("batch", "0").c_str()); if (batch <= 0 || batch > Q) batch = Q; int reps = atoi(arg("reps", "3").c_str());
  std::vector<int> kps; { std::string g = arg("kprimes", "10,20,50,100,200,500,1000,2000"); size_t p = 0; while (p < g.size()) { size_t e = g.find(',', p); if (e == std::string::npos) e = g.size(); kps.push_back(atoi(g.substr(p, e - p).c_str())); p = e + 1; } }
  const int kc = bc::kc_of(D); const size_t nb = (size_t)kc * 32; const int R = 10;
  std::vector<float> base((size_t)N * D), qf((size_t)Q * D); std::vector<int> gt((size_t)Q * 100);
  { FILE* f = fopen(argv[1], "rb"); if (!f || fread(base.data(), 4, base.size(), f) != base.size()) { fprintf(stderr, "base read failed\n"); return 1; } fclose(f);
    f = fopen(argv[4], "rb"); if (!f || fread(qf.data(), 4, qf.size(), f) != qf.size()) { fprintf(stderr, "query read failed\n"); return 1; } fclose(f);
    f = fopen(argv[6], "rb"); if (!f || fread(gt.data(), 4, gt.size(), f) != gt.size()) { fprintf(stderr, "gt read failed\n"); return 1; } fclose(f); }
  // ---- "index build": binarize, sort by popcount, pack (timed)
  double tb = now();
  std::vector<uint8_t> codes((size_t)N * nb, 0); std::vector<uint16_t> pop0(N);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < N; i++) { const float* v = &base[(size_t)i * D]; uint8_t* c = &codes[(size_t)i * nb]; int p = 0; for (int d = 0; d < D; d++) if (v[d] > 0.f) { c[d >> 3] |= 1 << (d & 7); p++; } pop0[i] = p; }
  std::vector<uint32_t> perm(N); { std::vector<long> cnt(D + 2, 0); for (long i = 0; i < N; i++) cnt[pop0[i] + 1]++; for (int p = 0; p <= D; p++) cnt[p + 1] += cnt[p]; for (long i = 0; i < N; i++) perm[cnt[pop0[i]]++] = i; }
  std::vector<uint8_t> S((size_t)N * nb);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < N; i++) memcpy(&S[(size_t)i * nb], &codes[(size_t)perm[i] * nb], nb);
  std::vector<uint8_t>().swap(codes);
  std::vector<uint8_t> Lt; bc::pack_tiles(S.data(), N, nb, nb, kc, 128, Lt); std::vector<uint8_t>().swap(S);
  int nLT = (N + 127) / 128; std::vector<uint16_t> lpop((size_t)nLT * 128, 0xFFFF); std::vector<int> bmin(nLT, 1 << 20);
  for (long i = 0; i < N; i++) { lpop[i] = pop0[perm[i]]; bmin[i >> 7] = std::min(bmin[i >> 7], (int)lpop[i]); }
  BcParams p{}; p.lib = up(Lt); p.libPop = up(lpop); p.tileBmin = up(bmin); uint32_t* d_perm = up(perm);
  CK(cudaDeviceSynchronize()); double buildSec = now() - tb;
  float* d_base = up(base); std::vector<float>().swap(base);
  printf("N=%ld D=%d (K=%d bits) Q=%d batch=%d | binarize+sort+pack+upload codes: %.2f s (no index)\n", N, D, kc * 256, Q, batch, buildSec);
  // ---- per-batch buffers
  const int maxkp = *std::max_element(kps.begin(), kps.end()); const int maxcap = bc_topk_cap(maxkp); const int nQTb = (batch + 63) / 64;
  float* d_qf; uint8_t* d_qt; unsigned long long *d_buf, *d_thr; unsigned int *d_cnt, *d_ovf; int *d_ra, *d_out;
  CK(cudaMalloc(&d_qf, (size_t)batch * D * 4)); CK(cudaMalloc(&d_qt, (size_t)nQTb * kc * 2048)); CK(cudaMemset(d_qt, 0, (size_t)nQTb * kc * 2048));
  CK(cudaMalloc(&d_buf, (size_t)batch * maxcap * 4 * 8)); CK(cudaMalloc(&d_thr, (size_t)batch * 8)); CK(cudaMalloc(&d_cnt, batch * 4)); CK(cudaMalloc(&d_ovf, 4)); CK(cudaMalloc(&d_ra, (size_t)nQTb * 64 * 4)); CK(cudaMalloc(&d_out, batch * R * 4));
  p.qry = d_qt; p.nLib = N; p.nLibTiles = nLT; p.kc = kc; p.LG = bc::pick_LG(kc, 1, 2);
  cudaFuncSetAttribute(k_rerank, cudaFuncAttributeMaxDynamicSharedMemorySize, (maxkp + 512) * 4 + 64);
  float* qpin; int* rpin; CK(cudaMallocHost(&qpin, qf.size() * 4)); memcpy(qpin, qf.data(), qf.size() * 4); CK(cudaMallocHost(&rpin, (size_t)Q * R * 4));  // pinned host buffers
  const bool prof = A.count("prof"); double tUp = 0, tTk = 0, tRr = 0;
  std::vector<int> res((size_t)Q * R); FILE* csv = A.count("csv") ? fopen(A["csv"].c_str(), "a") : nullptr;
  for (int mode = 0; mode < 2; mode++)  // 0 = with float re-rank, 1 = binary only (k' = 10, no re-rank)
    for (int kp : (mode ? std::vector<int>{10} : kps)) {
      if (kp > N) continue; const int cap = bc_topk_cap(kp); double best = 1e30; unsigned ovfTot = 0;
      for (int rep = 0; rep <= reps; rep++) {  // rep 0 = warm-up
        CK(cudaDeviceSynchronize()); double t0 = now(); ovfTot = 0;
        for (int b0 = 0; b0 < Q; b0 += batch) { int nq = std::min(batch, Q - b0);
          double ta = now();
          CK(cudaMemcpy(d_qf, qpin + (size_t)b0 * D, (size_t)nq * D * 4, cudaMemcpyHostToDevice));
          if (nq < batch) CK(cudaMemset(d_qt, 0, (size_t)nQTb * kc * 2048));
          k_binarize_q<<<(unsigned)(((long)nq * kc * 4 + 255) / 256), 256>>>(d_qf, nq, D, kc, d_qt);
          p.nQ = nq; p.nQTiles = (nq + 63) / 64;
          if (prof) { CK(cudaDeviceSynchronize()); tUp += now() - ta; ta = now(); }
          int capUse = cap; unsigned ovf = bc_topk(p, kp, capUse, d_buf, d_thr, d_cnt, d_ra, d_ovf);
          if (ovf) { ovfTot += ovf; capUse = cap * 4; ovf = bc_topk(p, kp, capUse, d_buf, d_thr, d_cnt, d_ra, d_ovf); if (ovf) { fprintf(stderr, "top-k overflow persists at 4x cap\n"); return 3; } }  // exactness: retry (time included)
          if (prof) { CK(cudaDeviceSynchronize()); tTk += now() - ta; ta = now(); }
          k_rerank<<<nq, 256, (kp + 512) * 4 + 64>>>(d_base, d_qf, D, d_buf, capUse, kp, d_perm, R, d_out, mode);
          CK(cudaMemcpy(rpin + (size_t)b0 * R, d_out, (size_t)nq * R * 4, cudaMemcpyDeviceToHost));
          if (prof) { tRr += now() - ta; } }
        memcpy(res.data(), rpin, (size_t)Q * R * 4);
        double sec = now() - t0; if (rep > 0) best = std::min(best, sec);
      }
      double hit = 0; for (int q = 0; q < Q; q++) for (int i = 0; i < R; i++) { int id = res[(size_t)q * R + i]; for (int j = 0; j < R; j++) if (gt[(size_t)q * 100 + j] == id) { hit++; break; } }
      double recall = hit / ((double)Q * R), qps = Q / best;
      if (prof) { printf("   [prof, avg per pass incl. warm-up] upload+binarize %.2f ms, top-k' %.2f ms, rerank+download %.2f ms\n", tUp * 1e3 / (reps + 1), tTk * 1e3 / (reps + 1), tRr * 1e3 / (reps + 1)); tUp = tTk = tRr = 0; }
      printf("%-22s k'=%-5d recall@10=%.4f  QPS=%.0f  (%.2f ms per %d-query batch; %.3e Hamming comparisons/s)  retried_batches_overflow=%u\n", mode ? "binary only (no rerank)" : "binary + float rerank", kp, recall, qps, best * 1e3 * batch / Q, batch, (double)Q * N / best, ovfTot);
      if (csv) { fprintf(csv, "%s,%ld,%d,kprime=%d,1xH100,%d,%.5f,%.1f,%.2f\n", mode ? "bitcore_binary_only" : "bitcore_binary+float_rerank", N, D, kp, batch, recall, qps, buildSec); fflush(csv); }
    }
  return 0;
}
