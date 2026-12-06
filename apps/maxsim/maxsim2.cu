// Exhaustive binary late interaction (ColBERT MaxSim) on the 1-bit tensor core, variable-length documents, multi-GPU.
//   score(q, d) = sum_{i < 32} max_{j < ntok(d)} (128 - Hamming(q_i, d_j))          (integer, exact)
// Token = 128 sign bits b, stored as the 256-bit vector [b, ~b] so that popcount(q AND d) = 128 - Hamming; K = 256 = one wgmma.
// Variable length: a document with n tokens occupies NB = ceil(n / 8) blocks of 8 token vectors (256 bytes per block in BGMMA
// order; unused slots are all-zero and never win the max). Documents are grouped into length classes by NB; class NB is searched
// with wgmma m64nNk256 where N = 8 * NB * M (rounded up to a multiple of 16 above 64) covers M = max(1, 16 / NB) whole documents (N <= 128 for NB <= 16, one document per
// wgmma above that), so the tensor-core work is proportional to the padded token count instead of a fixed 128 slots per document.
// Epilogue in registers: per document, per-row max over its NB*4 accumulators + a 4-lane shuffle, sum over the 32 rows of each of
// the two queries in the 64-row query tile, then per-query candidate buffers and the engine's exact top-k compaction.
// Multi-GPU: documents are dealt round-robin (within each length class) to the GPUs; every GPU returns its exact top-k and the host
// merges them. Result order: score descending, ties by ascending pid.
//
// Optional second stage (kprime=K'): float MaxSim rerank of the K' binary candidates of every query (fp16 token vectors gathered from
// host memory, fp32 SGEMM on the GPU), so that the timing is end-to-end from binarized queries to final results.
// usage: maxsim2 <enc_dir> [k=1000] [batch=0 (all)] [gpus=0] [reps=2] [ref=<file> refq=N] [check=nq] [out=<file>] [csv=<file>]
//                 [kprime=K' kout=K_out outrr=<file> emb=<doc_emb.f16>]
//                 [LB=128] [nq=N] [fixed=1 (pad every doc to 128 slots: the fixed-slot layout of maxsim.cu, for comparison)]
//   enc_dir holds either doc_bits.bin (16 bytes/token) + doc_ntok.u8 + q_bits.bin (32 x 16 bytes/query), or the fixed-slot files of maxsim.cu
//   doc_codes.bin (128 slots x 32 bytes/doc) + doc_ntok.u8 + q_codes.bin (32 x 32 bytes/query).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <chrono>
#include <algorithm>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <omp.h>
#include "../../kernels/bitcore_topk.cuh"
#include "../../kernels/wgmma_b1_anyn.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define MS_BIAS 8192
typedef unsigned long long u64;

struct Ms2Params {
  const uint8_t* lib;      // documents of this class, NB*256 bytes each
  const uint32_t* docId;   // pid of every document of this class
  const uint8_t* qry;      // nQTiles tiles of 2048 bytes (2 queries x 32 tokens each)
  u64* tkBuf; const u64* tkThr; unsigned int* tkCnt; int tkCap;
  int nQ, nQTiles, LG, qSplit, docStart, docCount;
};
template <int NB, int M>
__global__ void __launch_bounds__(128, 1) ms2_kernel(Ms2Params p) {
  constexpr int N0 = NB * 8 * M, RD = NB * 4, DB = NB * 256;  // columns of M documents, accumulators per document per thread, bytes per document
  constexpr int N = N0 > 64 ? (N0 + 15) / 16 * 16 : N0;       // ptxas only accepts multiples of 16 above 64: the extra 8 columns (next document) are computed and ignored
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x / p.qSplit, part = blockIdx.x % p.qSplit;
  const int d0 = p.docStart + g * p.LG, nT = min(p.LG, p.docStart + p.docCount - d0);
  const int qBeg = (int)((long)p.nQTiles * part / p.qSplit), qEnd = (int)((long)p.nQTiles * (part + 1) / p.qSplit);
  const uint32_t smLib = (uint32_t)__cvta_generic_to_shared(sm), smQ = smLib + p.LG * DB, smBar = smQ + 2 * 2048;
  int* part_ = (int*)(sm + p.LG * DB + 2 * 2048 + 64);  // [LG][4 warps] partial sums
  if (tid == 0) { bc_mbar_init(smBar); bc_mbar_init(smBar + 8); bc_mbar_init(smBar + 16); }
  __syncthreads();
  if (tid == 0) { bc_tma_load(smLib, p.lib + (size_t)d0 * DB, nT * DB, smBar); if (qEnd > qBeg) bc_tma_load(smQ, p.qry + (size_t)qBeg * 2048, 2048, smBar + 8); }
  bc_mbar_wait(smBar, 0);
  int d[N / 2];
  for (int j = qBeg; j < qEnd; j++) {
    const int jj = j - qBeg, buf = jj & 1;
    if (tid == 0 && j + 1 < qEnd) bc_tma_load(smQ + (buf ^ 1) * 2048, p.qry + (size_t)(j + 1) * 2048, 2048, smBar + 8 + 8 * (buf ^ 1));
    bc_mbar_wait(smBar + 8 + 8 * buf, (jj >> 1) & 1);
    const uint64_t dq = wgmma_desc(smQ + buf * 2048, 128, 256);
    for (int w = 0; w * M < nT; w++) {  // one wgmma = M whole documents (slots past nT, and the rounding columns, read stale smem and are ignored below)
      wgmma_fence(); wgmma_b1_init_n<N>(d, dq, wgmma_desc(smLib + w * M * DB, 128, 256)); wgmma_commit(); wgmma_wait0();
#pragma unroll
      for (int m = 0; m < M; m++) {
        const int* e = d + m * RD; int m0 = e[0], m1 = e[2];  // accumulator i: row r0 + 8*((i>>1)&1), column 8*(i>>2) + 2*(lane%4) + (i&1)
#pragma unroll
        for (int i = 0; i < RD; i += 4) { m0 = max(m0, max(e[i], e[i + 1])); m1 = max(m1, max(e[i + 2], e[i + 3])); }
        int x = __shfl_xor_sync(0xffffffff, m0 | (m1 << 16), 1); m0 = max(m0, x & 0xffff); m1 = max(m1, x >> 16);  // row max over the 4 lanes that share the rows
        x = __shfl_xor_sync(0xffffffff, m0 | (m1 << 16), 2); m0 = max(m0, x & 0xffff); m1 = max(m1, x >> 16);
        int s = m0 + m1;
        s += __shfl_xor_sync(0xffffffff, s, 4); s += __shfl_xor_sync(0xffffffff, s, 8); s += __shfl_xor_sync(0xffffffff, s, 16);  // 16 rows of this warp
        if (lane == 0) part_[(w * M + m) * 4 + warp] = s;
      }
    }
    __syncthreads();
    for (int x = tid; x < 2 * nT; x += 128) {  // one (document, query of this tile) per iteration
      const int t = x >> 1, qi = x & 1; const int q = j * 2 + qi;
      if (q < p.nQ) {
        const int score = part_[t * 4 + 2 * qi] + part_[t * 4 + 2 * qi + 1];
        const u64 key = ((u64)(uint32_t)(MS_BIAS - score) << 32) | p.docId[d0 + t];
        if (key < p.tkThr[q]) { unsigned int s = atomicAdd(&p.tkCnt[q], 1u); if (s < (unsigned)p.tkCap) p.tkBuf[(size_t)q * p.tkCap + s] = key; }
      }
    }
    __syncthreads();
  }
}
#ifndef MS_MODE
#define MS_MODE 0
#endif
// documents per wgmma for class NB. mode 0: N <= 128 columns; mode 1: also pairs of documents for NB 9..16 (N <= 256, no rounding waste); mode 2: N <= 256 for every class
static constexpr int ms_M(int NB) { return MS_MODE == 2 ? (32 / NB > 0 ? 32 / NB : 1) : MS_MODE == 1 ? (NB <= 8 ? 16 / NB : NB <= 16 ? 2 : 1) : (16 / NB > 0 ? 16 / NB : 1); }
static size_t ms_smem(int NB, int LG) { return (size_t)LG * NB * 256 + 2 * 2048 + 64 + (size_t)LG * 16; }
static void ms2_launch(int NB, const Ms2Params& p, int grid, bool attrOnly) {
  const size_t smem = ms_smem(NB, p.LG);
  switch (NB) {
#define C(n) case n: if (attrOnly) CK(cudaFuncSetAttribute(ms2_kernel<n, ms_M(n)>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); else ms2_kernel<n, ms_M(n)><<<grid, 128, smem>>>(p); break;
    C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16) C(17) C(18) C(19) C(20) C(21) C(22) C(23) C(24)
    C(25) C(26) C(27) C(28) C(29) C(30) C(31) C(32)
#undef C
    default: fprintf(stderr, "bad class %d\n", NB); exit(1);
  }
  if (!attrOnly) CK(cudaGetLastError());
}

// ---- float rerank: candidates' fp16 token vectors are gathered on the host, converted to fp32 on the GPU, one SGEMM per query
// (32 query tokens x all tokens of its candidates), then max over each candidate's tokens and sum over the 32 query tokens.
__global__ void k_h2f(const __half* in, float* out, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = __half2float(in[i]); }
__global__ void k_maxsum(const float* C, const int* cstart, const int* clen, float* score, int ncand) {  // C: 32 x T column-major; one warp per candidate
  const int c = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, r = threadIdx.x & 31; if (c >= ncand) return;
  const int t0 = cstart[c], n = clen[c]; float m = n ? -1e30f : 0.f; for (int t = 0; t < n; t++) m = fmaxf(m, C[(size_t)(t0 + t) * 32 + r]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m += __shfl_xor_sync(0xffffffff, m, o);
  if (r == 0) score[c] = m;
}
struct Rerank { cublasHandle_t h; __half *hTok, *dTok16, *dQ16; float *dTok, *dQ, *dC, *dScore; int *dStart, *dLen; std::vector<int> start, len; std::vector<float> score; long TB; int maxCand; };
struct Cls { int NB, M, LG; long n; uint8_t* dLib; uint32_t* dId; };
struct Shard {
  int dev; std::vector<Cls> cls; long nDocs = 0; size_t libBytes = 0;
  uint8_t* dQ; u64 *d_buf, *d_thr; unsigned int *d_cnt, *d_ovf; int* d_ra; u64* hres;  // hres: pinned, maxBatch * k keys
  unsigned ovf = 0; Rerank rr;
};
// exact top-k of one query batch on one shard (queries already uploaded to s.dQ); the k best keys per query end up in s.hres
static void shard_search(Shard& s, int nq, int k, int cap) {
  Ms2Params p{}; p.qry = s.dQ; p.nQ = nq; p.nQTiles = (nq + 1) / 2; p.tkBuf = s.d_buf; p.tkThr = s.d_thr; p.tkCnt = s.d_cnt; p.tkCap = cap;
  CK(cudaMemset(s.d_thr, 0xFF, (size_t)nq * 8)); CK(cudaMemset(s.d_cnt, 0, (size_t)nq * 4)); CK(cudaMemset(s.d_ovf, 0, 4));
  long seen = 0;
  for (const Cls& c : s.cls) {  // longest documents first: they score highest, so the bound tightens early
    p.lib = c.dLib; p.docId = c.dId; p.LG = c.LG; long start = 0;
    while (start < c.n) {
      long n = std::min(c.n - start, std::max<long>(cap / 2, 3 * seen)); if (n < c.n - start) n = std::max<long>(c.LG, n / c.LG * c.LG);
      p.docStart = (int)start; p.docCount = (int)n; const int groups = (int)((n + c.LG - 1) / c.LG); p.qSplit = std::max(1, std::min(p.nQTiles, 2112 / groups));
      static const bool prof = getenv("MS_PROF") != nullptr; double t0 = 0, t1 = 0; if (prof) { CK(cudaDeviceSynchronize()); t0 = now(); }
      ms2_launch(c.NB, p, groups * p.qSplit, false); if (prof) { CK(cudaDeviceSynchronize()); t1 = now(); }
      bc_topk_compact<<<(unsigned)nq, cap >= 1024 ? 512 : 256, cap * 8>>>(s.d_buf, s.d_cnt, s.d_ra, s.d_thr, k, cap, s.d_ovf);
      if (prof) { CK(cudaDeviceSynchronize()); fprintf(stderr, "  [prof gpu %d] NB=%d M=%d LG=%d docs=%ld qSplit=%d: search %.1f ms (%.3e bit-MAC/s), compact %.1f ms\n", s.dev, c.NB, c.M, c.LG, n, p.qSplit, (t1 - t0) * 1e3, (double)n * c.NB * 8 * nq * 32 * 256 / (t1 - t0), (now() - t1) * 1e3); }
      start += n; seen += n;
    }
  }
  unsigned ovf = 0; CK(cudaMemcpy(&ovf, s.d_ovf, 4, cudaMemcpyDeviceToHost)); s.ovf += ovf;
  CK(cudaMemcpy2D(s.hres, (size_t)k * 8, s.d_buf, (size_t)cap * 8, (size_t)k * 8, nq, cudaMemcpyDeviceToHost));
}
static std::vector<uint8_t> readall(const std::string& fn, bool must = true) {
  std::vector<uint8_t> v; FILE* f = fopen(fn.c_str(), "rb"); if (!f) { if (must) { fprintf(stderr, "cannot open %s\n", fn.c_str()); exit(1); } return v; }
  struct stat st; stat(fn.c_str(), &st); v.resize(st.st_size); size_t got = 0; while (got < v.size()) { size_t r = fread(v.data() + got, 1, std::min<size_t>(v.size() - got, 1 << 30), f); if (!r) break; got += r; }
  fclose(f); if (got != v.size()) { fprintf(stderr, "short read %s\n", fn.c_str()); exit(1); } return v;
}
static bool exists(const std::string& fn) { struct stat st; return stat(fn.c_str(), &st) == 0; }
static inline int ham128(const uint8_t* a, const uint8_t* b) { uint64_t x0, x1, y0, y1; memcpy(&x0, a, 8); memcpy(&x1, a + 8, 8); memcpy(&y0, b, 8); memcpy(&y1, b + 8, 8); return __builtin_popcountll(x0 ^ y0) + __builtin_popcountll(x1 ^ y1); }

int main(int argc, char** argv) {
  if (argc < 2) { printf("usage: %s enc_dir [k=1000] [batch=0] [gpus=0] [reps=2] [ref=.. refq=..] [check=nq] [out=..] [csv=..] [LB=128] [nq=..] [fixed=1]\n", argv[0]); return 1; }
  const std::string dir = argv[1]; std::map<std::string, std::string> A;
  for (int i = 2; i < argc; i++) { std::string s = argv[i]; size_t e = s.find('='); if (e != std::string::npos) A[s.substr(0, e)] = s.substr(e + 1); }
  auto arg = [&](const char* k, const char* d) { return A.count(k) ? A[k] : std::string(d); };
  const int k = atoi(arg("k", "1000").c_str()), reps = atoi(arg("reps", "2").c_str()), LB = atoi(arg("LB", "128").c_str()); const bool fixed = A.count("fixed");
  const int kprime = atoi(arg("kprime", "0").c_str()), kout = atoi(arg("kout", "0").c_str()); const bool doRR = kprime > 0;  // kprime: candidates from the binary stage (<= k), kout: results after the float rerank
  std::vector<int> gpus; { std::string g = arg("gpus", "0"); size_t p = 0; while (p < g.size()) { size_t e = g.find(',', p); if (e == std::string::npos) e = g.size(); gpus.push_back(atoi(g.substr(p, e - p).c_str())); p = e + 1; } }
  const int G = (int)gpus.size();
  // ---- load: token bits (16 bytes per token, variable length) for documents and queries
  double tl = now(); std::vector<uint8_t> ntok = readall(dir + "/doc_ntok.u8"); const long N = (long)ntok.size();
  std::vector<long> off(N + 1, 0); for (long i = 0; i < N; i++) off[i + 1] = off[i] + ntok[i];
  std::vector<uint8_t> dbits, qbits;
  if (exists(dir + "/doc_bits.bin")) { dbits = readall(dir + "/doc_bits.bin"); qbits = readall(dir + "/q_bits.bin"); if ((long)dbits.size() != off[N] * 16) { fprintf(stderr, "doc_bits size mismatch\n"); return 1; } }
  else {  // fixed-slot files: 128 slots x [b, ~b] per document
    std::vector<uint8_t> dc = readall(dir + "/doc_codes.bin"), qc = readall(dir + "/q_codes.bin"); if ((long)dc.size() != N * 4096) { fprintf(stderr, "doc_codes size mismatch\n"); return 1; }
    dbits.resize((size_t)off[N] * 16); qbits.resize(qc.size() / 2);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) for (int j = 0; j < ntok[i]; j++) memcpy(&dbits[(size_t)(off[i] + j) * 16], &dc[(size_t)i * 4096 + j * 32], 16);
    for (size_t t = 0; t < qc.size() / 32; t++) memcpy(&qbits[t * 16], &qc[t * 32], 16);
  }
  int Q = (int)(qbits.size() / 512); if (A.count("nq")) Q = std::min(Q, atoi(A["nq"].c_str()));
  int batch = atoi(arg("batch", "0").c_str()); if (batch <= 0 || batch > Q) batch = Q;
  const double tLoad = now() - tl; tl = now();
  // ---- length classes and shards
  std::vector<int> cls(N); std::vector<long> cnt(33, 0); long padTok = 0;
  for (long i = 0; i < N; i++) { int nb = fixed ? 16 : std::max(1, (ntok[i] + 7) / 8); if (nb > 32) { fprintf(stderr, "doc %ld too long\n", i); return 1; } cls[i] = nb; cnt[nb]++; padTok += nb * 8; }
  std::vector<std::vector<uint32_t>> ids(33); for (int nb = 1; nb <= 32; nb++) ids[nb].reserve(cnt[nb]); for (long i = 0; i < N; i++) ids[cls[i]].push_back((uint32_t)i);
  const int cap = bc_topk_cap(k); std::vector<Shard> S(G); size_t gpuBytes = 0;
  for (int g = 0; g < G; g++) {
    Shard& s = S[g]; s.dev = gpus[g]; CK(cudaSetDevice(s.dev));
    for (int nb = 32; nb >= 1; nb--) { if (!cnt[nb]) continue;
      Cls c; c.NB = nb; c.M = ms_M(nb); c.LG = c.M * std::max(1, LB / (nb * c.M)); c.n = (cnt[nb] - g + G - 1) / G; if (!c.n) continue;
      std::vector<uint8_t> h((size_t)c.n * nb * 256, 0); std::vector<uint32_t> hid(c.n);
#pragma omp parallel for schedule(static)
      for (long t = 0; t < c.n; t++) { const uint32_t pid = ids[nb][(size_t)t * G + g]; hid[t] = pid; uint8_t* dst = &h[(size_t)t * nb * 256];
        for (int j = 0; j < ntok[pid]; j++) { const uint8_t* b = &dbits[(size_t)(off[pid] + j) * 16]; uint8_t* o = dst + (j / 8) * 256 + (j % 8) * 16; memcpy(o, b, 16); for (int x = 0; x < 16; x++) o[128 + x] = (uint8_t)~b[x]; } }
      CK(cudaMalloc(&c.dLib, h.size() + 65536)); CK(cudaMemcpy(c.dLib, h.data(), h.size(), cudaMemcpyHostToDevice)); CK(cudaMalloc(&c.dId, (size_t)c.n * 4)); CK(cudaMemcpy(c.dId, hid.data(), (size_t)c.n * 4, cudaMemcpyHostToDevice));
      Ms2Params pp{}; pp.LG = c.LG; ms2_launch(nb, pp, 0, true);
      s.cls.push_back(c); s.nDocs += c.n; s.libBytes += h.size(); }
    CK(cudaFuncSetAttribute(bc_topk_compact, cudaFuncAttributeMaxDynamicSharedMemorySize, cap * 8));
    const size_t nQT = (batch + 1) / 2; CK(cudaMalloc(&s.dQ, nQT * 2048 + 4096)); CK(cudaMalloc(&s.d_buf, (size_t)batch * cap * 8)); CK(cudaMalloc(&s.d_thr, (size_t)batch * 8));
    CK(cudaMalloc(&s.d_cnt, (size_t)batch * 4)); CK(cudaMalloc(&s.d_ovf, 4)); CK(cudaMalloc(&s.d_ra, (size_t)batch * 4)); CK(cudaMallocHost(&s.hres, (size_t)batch * k * 8));
    CK(cudaDeviceSynchronize()); gpuBytes += s.libBytes;
  }
  // ---- float rerank state (optional)
  const __half* demb = nullptr; std::vector<uint8_t> qembRaw; std::vector<int> finPid; std::vector<float> finScore; const int KO = doRR ? std::min(kout > 0 ? kout : kprime, kprime) : 0;
  if (doRR) {
    if (kprime > k) { fprintf(stderr, "kprime must be <= k\n"); return 1; }
    const std::string fe = arg("emb", (dir + "/doc_emb.f16").c_str()); int fd = open(fe.c_str(), O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st) || st.st_size != off[N] * 256) { fprintf(stderr, "doc_emb.f16 missing or wrong size\n"); return 1; }
    demb = (const __half*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); if (demb == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); return 1; }
    qembRaw = readall(dir + "/q_emb.f16"); if (qembRaw.size() < (size_t)Q * 8192) { fprintf(stderr, "q_emb.f16 too small\n"); return 1; }
    { long diff = 0; const uint16_t* h = (const uint16_t*)qembRaw.data();  // the query bits used by the binary stage must be the signs of these embeddings (fp16: positive <=> sign bit clear and non-zero)
      for (long t = 0; t < (long)Q * 32; t++) for (int j = 0; j < 128; j++) { const uint16_t v = h[t * 128 + j]; const int bit = (v & 0x7fff) != 0 && !(v >> 15); diff += bit != ((qbits[t * 16 + j / 8] >> (j % 8)) & 1); }
      printf("  query binarization check: sign(q_emb) vs q bits: %ld differing bits of %ld\n", diff, (long)Q * 32 * 128); if (diff) return 1; }
    finPid.assign((size_t)Q * KO, -1); finScore.assign((size_t)Q * KO, 0.f); omp_set_max_active_levels(2);
    for (auto& s : S) { CK(cudaSetDevice(s.dev)); Rerank& R = s.rr; R.TB = 1L << 21; R.maxCand = (int)std::min<long>(R.TB, (long)batch * kprime);
      if (cublasCreate(&R.h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }
      CK(cudaMallocHost(&R.hTok, (size_t)R.TB * 256)); CK(cudaMalloc(&R.dTok16, (size_t)R.TB * 256)); CK(cudaMalloc(&R.dTok, (size_t)R.TB * 512)); CK(cudaMalloc(&R.dC, (size_t)R.TB * 128));
      CK(cudaMalloc(&R.dQ16, (size_t)batch * 8192)); CK(cudaMalloc(&R.dQ, (size_t)batch * 16384)); CK(cudaMalloc(&R.dScore, (size_t)R.maxCand * 4)); CK(cudaMalloc(&R.dStart, (size_t)R.maxCand * 4)); CK(cudaMalloc(&R.dLen, (size_t)R.maxCand * 4));
      R.start.resize(R.maxCand); R.len.resize(R.maxCand); R.score.resize(R.maxCand); }
  }
  const double tPack = now() - tl;
  printf("maxsim2: %ld docs, %ld tokens (mean %.2f/doc), padded to %ld token slots (%.2f/doc)%s; %d queries, batch %d, k=%d cap=%d, %d GPU(s)\n", N, off[N], (double)off[N] / N, padTok, (double)padTok / N,
         fixed ? " [fixed 128 slots]" : "", Q, batch, k, cap, G);
  printf("  codes on GPU: %.2f GB total (%.2f GB per GPU); load %.1f s, pack+upload %.1f s (this is the whole 'index build')\n", gpuBytes / 1e9, gpuBytes / 1e9 / G, tLoad, tPack);
  // ---- search
  uint8_t* hq; CK(cudaMallocHost(&hq, (size_t)((batch + 1) / 2) * 2048));
  std::vector<u64> res((size_t)Q * k); std::vector<double> lat; double best = 1e30;
  auto run_batch = [&](int b0, int nq) {
    const size_t qb = (size_t)((nq + 1) / 2) * 2048; memset(hq, 0, qb);
    for (long v = 0; v < (long)nq * 32; v++) { const uint8_t* b = &qbits[((size_t)b0 * 32 + v) * 16]; uint8_t* o = hq + (v / 64) * 2048 + ((v % 64) / 8) * 256 + (v % 8) * 16; memcpy(o, b, 16); for (int x = 0; x < 16; x++) o[128 + x] = (uint8_t)~b[x]; }
#pragma omp parallel for num_threads(G) schedule(static, 1)
    for (int g = 0; g < G; g++) { Shard& s = S[g]; CK(cudaSetDevice(s.dev)); CK(cudaMemcpy(s.dQ, hq, qb, cudaMemcpyHostToDevice)); shard_search(s, nq, k, cap); }
    if (G == 1) memcpy(&res[(size_t)b0 * k], S[0].hres, (size_t)nq * k * 8);
    else {
#pragma omp parallel for num_threads(16) schedule(static) if (nq >= 1024)  // small batches: serial (resizing the OpenMP team between the per-GPU region and this one costs tens of ms)
      for (int q = 0; q < nq; q++) { int pos[16] = {0}; u64* o = &res[(size_t)(b0 + q) * k];  // G-way merge of sorted lists (missing slots are ~0)
        for (int i = 0; i < k; i++) { int bg = 0; u64 bv = ~0ull; for (int g = 0; g < G; g++) { if (pos[g] < k) { const u64 v = S[g].hres[(size_t)q * k + pos[g]]; if (v < bv) { bv = v; bg = g; } } } o[i] = bv; pos[bg]++; } }
    }
  };
  // float rerank of the kprime binary candidates of every query of the batch; the queries are split across the GPUs
  const int gatherThreads = std::max(1, std::min(32, 160 / G));
  auto rerank_batch = [&](int b0, int nq) {
#pragma omp parallel for num_threads(G) schedule(static, 1)
    for (int g = 0; g < G; g++) { Shard& s = S[g]; Rerank& R = s.rr; CK(cudaSetDevice(s.dev));
      const int qa = b0 + (int)((long)nq * g / G), qb = b0 + (int)((long)nq * (g + 1) / G); if (qb <= qa) continue;
      CK(cudaMemcpy(R.dQ16, qembRaw.data() + (size_t)qa * 8192, (size_t)(qb - qa) * 8192, cudaMemcpyHostToDevice));
      k_h2f<<<(unsigned)(((size_t)(qb - qa) * 4096 + 255) / 256), 256>>>(R.dQ16, R.dQ, (size_t)(qb - qa) * 4096);
      int q = qa;
      while (q < qb) {  // sub-batch of whole queries that fits the token buffer
        long T = 0; int nc = 0, q2 = q;
        while (q2 < qb) { long tq = 0; for (int i = 0; i < kprime; i++) { const u64 key = res[(size_t)q2 * k + i]; if (key != ~0ull) tq += ntok[(uint32_t)key]; }
          if (q2 > q && (T + tq > R.TB || nc + kprime > R.maxCand)) break; if (tq > R.TB) { fprintf(stderr, "token buffer too small\n"); exit(1); }
          for (int i = 0; i < kprime; i++) { const u64 key = res[(size_t)q2 * k + i]; const int n = key != ~0ull ? ntok[(uint32_t)key] : 0; R.start[nc] = (int)T; R.len[nc] = n; T += n; nc++; }
          q2++; }
#pragma omp parallel for num_threads(gatherThreads) schedule(dynamic, 64) if (nc >= 4096)
        for (int c = 0; c < nc; c++) { if (!R.len[c]) continue; const u64 key = res[(size_t)(q + c / kprime) * k + c % kprime]; memcpy(R.hTok + (size_t)R.start[c] * 128, demb + (size_t)off[(uint32_t)key] * 128, (size_t)R.len[c] * 256); }
        CK(cudaMemcpy(R.dTok16, R.hTok, (size_t)T * 256, cudaMemcpyHostToDevice)); k_h2f<<<(unsigned)(((size_t)T * 128 + 255) / 256), 256>>>(R.dTok16, R.dTok, (size_t)T * 128);
        for (int qq = q; qq < q2; qq++) { const int c0 = (qq - q) * kprime; const int t0 = R.start[c0], t1 = R.start[c0 + kprime - 1] + R.len[c0 + kprime - 1]; if (t1 == t0) continue; const float one = 1.f, zero = 0.f;
          if (cublasSgemm(R.h, CUBLAS_OP_T, CUBLAS_OP_N, 32, t1 - t0, 128, &one, R.dQ + (size_t)(qq - qa) * 4096, 128, R.dTok + (size_t)t0 * 128, 128, &zero, R.dC + (size_t)t0 * 32, 32) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "sgemm failed\n"); exit(1); } }
        CK(cudaMemcpy(R.dStart, R.start.data(), (size_t)nc * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(R.dLen, R.len.data(), (size_t)nc * 4, cudaMemcpyHostToDevice));
        k_maxsum<<<(nc + 7) / 8, 256>>>(R.dC, R.dStart, R.dLen, R.dScore, nc); CK(cudaMemcpy(R.score.data(), R.dScore, (size_t)nc * 4, cudaMemcpyDeviceToHost));
#pragma omp parallel for num_threads(gatherThreads) schedule(static) if (nc >= 4096)
        for (int qq = q; qq < q2; qq++) { std::vector<std::pair<float, uint32_t>> v; v.reserve(kprime);  // order: float score descending, ties by ascending pid
          for (int i = 0; i < kprime; i++) { const u64 key = res[(size_t)qq * k + i]; if (key != ~0ull) v.emplace_back(-R.score[(qq - q) * kprime + i], (uint32_t)key); }
          const int keep = std::min<int>(KO, (int)v.size()); std::partial_sort(v.begin(), v.begin() + keep, v.end());
          for (int i = 0; i < keep; i++) { finPid[(size_t)qq * KO + i] = (int)v[i].second; finScore[(size_t)qq * KO + i] = -v[i].first; } }
        q = q2; }
    }
  };
  double bestBin = 0, bestRR = 0;
  for (int r = 0; r <= reps; r++) { for (auto& s : S) s.ovf = 0; std::vector<double> l; double t0 = now(), tBin = 0, tRR = 0;
    for (int b0 = 0; b0 < Q; b0 += batch) { const int nq = std::min(batch, Q - b0); const double tb = now(); run_batch(b0, nq); const double tm = now(); if (doRR) rerank_batch(b0, nq); const double te = now();
      tBin += tm - tb; tRR += te - tm; l.push_back(te - tb); }
    const double sec = now() - t0; if (r && sec < best) { best = sec; lat = l; bestBin = tBin; bestRR = tRR; } }
  unsigned ovfTot = 0; for (auto& s : S) ovfTot += s.ovf;
  std::sort(lat.begin(), lat.end()); const double lmean = best / lat.size(), l50 = lat[lat.size() / 2], l99 = lat[std::min(lat.size() - 1, (size_t)(lat.size() * 0.99))];
  const double tokpairs = (double)Q * 32 * padTok;
  printf("%s top-%d: %.2f ms for %d queries -> %.1f queries/s | per batch of %d: mean %.3f ms, median %.3f ms, p99 %.3f ms | overflowed queries=%u\n",
         doRR ? "END-TO-END (binarized queries in -> binary exhaustive -> float rerank -> results out)" : "binary MaxSim exhaustive", k, best * 1e3, Q, Q / best, batch, lmean * 1e3, l50 * 1e3, l99 * 1e3, ovfTot);
  printf("  binary stage (pack+upload queries, exhaustive top-%d, download, merge): %.2f ms -> %.1f queries/s alone, %.3e query-doc scores/s, %.3e bit-MAC/s (padded slots)\n", k, bestBin * 1e3, Q / bestBin, (double)Q * N / bestBin, tokpairs * 256 / bestBin);
  if (doRR) printf("  float rerank stage (kprime=%d -> top-%d; host gather of fp16 token vectors, fp32 SGEMM, max/sum, sort): %.2f ms -> %.1f queries/s alone\n", kprime, KO, bestRR * 1e3, Q / bestRR);
  bool ok = ovfTot == 0;
  if (A.count("check")) {  // CPU brute force for evenly spaced queries: full ranking by (score desc, pid asc), compare top-k element-exactly
    const int nq = std::min(Q, atoi(A["check"].c_str())); long bad = 0;
    for (int c = 0; c < nq; c++) { const int q = (int)((long)c * Q / nq); std::vector<u64> keys(N); const uint8_t* qv = &qbits[(size_t)q * 512];
#pragma omp parallel for schedule(dynamic, 4096)
      for (long dd = 0; dd < N; dd++) { int sc = 0; const uint8_t* dv = &dbits[(size_t)off[dd] * 16];
        for (int i = 0; i < 32; i++) { int m = 0; for (int j = 0; j < ntok[dd]; j++) m = std::max(m, 128 - ham128(qv + i * 16, dv + j * 16)); sc += m; }
        keys[dd] = ((u64)(uint32_t)(MS_BIAS - sc) << 32) | (uint32_t)dd; }
      const int kk = (int)std::min<long>(k, N); std::partial_sort(keys.begin(), keys.begin() + kk, keys.end());
      for (int i = 0; i < kk; i++) if (keys[i] != res[(size_t)q * k + i]) bad++; }
    printf("  check vs CPU brute force: %d queries x top-%d, %ld mismatches -> %s\n", nq, k, bad, bad ? "FAIL" : "EXACT"); ok = ok && bad == 0;
  }
  if (A.count("ref")) {  // reference file: nq x 1000 x (int32 pid, int32 score)
    std::vector<uint8_t> rb = readall(A["ref"]); const int nq = std::min<long>(std::min(Q, atoi(arg("refq", "1000000").c_str())), rb.size() / 8000); const int* ref = (const int*)rb.data();
    long bad = 0, badScore = 0; const int kk = std::min(k, 1000);
    for (int q = 0; q < nq; q++) for (int i = 0; i < kk; i++) { const u64 key = res[(size_t)q * k + i]; const int doc = (int)(uint32_t)key, sc = MS_BIAS - (int)(key >> 32);
      if (sc != ref[((size_t)q * 1000 + i) * 2 + 1]) badScore++; if (doc != ref[((size_t)q * 1000 + i) * 2]) bad++; }
    printf("  check vs reference file: %d queries x top-%d: %ld doc mismatches, %ld score mismatches -> %s\n", nq, kk, bad, badScore, bad || badScore ? "FAIL" : "EXACT"); ok = ok && !bad && !badScore;
  }
  if (A.count("out")) { FILE* f = fopen(A["out"].c_str(), "wb"); std::vector<int> o((size_t)Q * k * 2); for (size_t i = 0; i < res.size(); i++) { o[2 * i] = (int)(uint32_t)res[i]; o[2 * i + 1] = MS_BIAS - (int)(res[i] >> 32); } fwrite(o.data(), 4, o.size(), f); fclose(f); }
  if (A.count("outrr") && doRR) { FILE* f = fopen(A["outrr"].c_str(), "wb"); fwrite(finPid.data(), 4, finPid.size(), f); fwrite(finScore.data(), 4, finScore.size(), f); fclose(f); }  // Q*KO int32 pids, then Q*KO float32 scores
  if (A.count("csv")) { FILE* f = fopen(A["csv"].c_str(), "a");  // dir,N,tokens,padded_slots,fixed,gpus,Q,batch,k,kprime,kout,total_ms,qps,binary_ms,rerank_ms,lat_mean_ms,lat_p50_ms,lat_p99_ms,bit_mac_per_s,gpu_code_GB,pack_s,overflow,exact
    fprintf(f, "%s,%ld,%ld,%ld,%d,%d,%d,%d,%d,%d,%d,%.3f,%.2f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4e,%.2f,%.1f,%u,%d\n", dir.c_str(), N, off[N], padTok, fixed ? 1 : 0, G, Q, batch, k, kprime, KO, best * 1e3, Q / best, bestBin * 1e3, bestRR * 1e3,
            lmean * 1e3, l50 * 1e3, l99 * 1e3, tokpairs * 256 / bestBin, gpuBytes / 1e9, tPack, ovfTot, ok ? 1 : 0); fclose(f); }
  return ok ? 0 : 1;
}
