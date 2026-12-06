// Exact all-pairs (self-join) Tanimoto threshold search over N binary fingerprints, brute force:
// every one of the N(N-1)/2 pairs goes through the 1-bit tensor core; no popcount pruning, no approximation.
// usage: allpairs fp.bin N [key=value ...]
//   k=1024 (bits, file has k/8 bytes per row)  num=4 den=5 (Tanimoto >= num/den)  gpus=0 (comma list)
//   ham=T  (instead of Tanimoto: Hamming distance <= T; the third output field is then the Hamming distance)
//   chunk=4096 (library tiles per launch)  cap=67108864 (hit buffer per launch)  W=2 LG=6
//   verify=1 (CPU brute-force all pairs, compare complete hit lists; N <= ~1e6)   sample=1000000 (random pairs re-checked on CPU)
//   out=hits.bin (optional: uint32 i, uint32 j (original row ids, i<j), int32 c per hit)   csv=results/file.csv
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <parallel/algorithm>
#include <omp.h>
#include "../../kernels/bitcore.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static std::map<std::string, std::string> A;
static std::string arg(const char* k, const char* def) { return A.count(k) ? A[k] : def; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }

int main(int argc, char** argv) {
  if (argc < 3) { printf("usage: %s fp.bin N [key=value...]\n", argv[0]); return 1; }
  for (int i = 3; i < argc; i++) { std::string s = argv[i]; size_t e = s.find('='); if (e != std::string::npos) A[s.substr(0, e)] = s.substr(e + 1); }
  long N = atol(argv[2]); int K = atoi(arg("k", "1024").c_str()); size_t nb = K / 8; int kc = bc::kc_of(K);
  int num = atoi(arg("num", "4").c_str()), den = atoi(arg("den", "5").c_str());
  const int hamT = atoi(arg("ham", "-1").c_str()); const bool HAM = hamT >= 0;
  int chunk = atoi(arg("chunk", "4096").c_str()); size_t cap = atol(arg("cap", "67108864").c_str());
  int W = atoi(arg("W", "1").c_str()), LGcap = atoi(arg("LG", "2").c_str());
  std::vector<int> gpus; { std::string g = arg("gpus", "0"); size_t p = 0; while (p < g.size()) { size_t e = g.find(',', p); if (e == std::string::npos) e = g.size(); gpus.push_back(atoi(g.substr(p, e - p).c_str())); p = e + 1; } }
  // ---- load, sort by popcount
  double t0 = now();
  std::vector<uint8_t> raw((size_t)N * nb); { FILE* f = fopen(argv[1], "rb"); if (!f || fread(raw.data(), nb, N, f) != (size_t)N) { fprintf(stderr, "cannot read %ld rows from %s\n", N, argv[1]); return 1; } fclose(f); }
  std::vector<uint16_t> pop0(N);
#pragma omp parallel for
  for (long i = 0; i < N; i++) pop0[i] = bc::popcnt_bytes(&raw[i * nb], nb);
  std::vector<uint32_t> perm(N); { std::vector<long> cnt(K + 2, 0); for (long i = 0; i < N; i++) cnt[pop0[i] + 1]++; for (int p = 0; p <= K; p++) cnt[p + 1] += cnt[p]; for (long i = 0; i < N; i++) perm[cnt[pop0[i]]++] = i; }
  std::vector<uint8_t> S((size_t)N * nb);
#pragma omp parallel for
  for (long i = 0; i < N; i++) memcpy(&S[i * nb], &raw[(size_t)perm[i] * nb], nb);
  std::vector<uint8_t>().swap(raw);
  int nQT = (N + 63) / 64, nLT = (N + 127) / 128;
  std::vector<uint8_t> Qt, Lt; bc::pack_tiles(S.data(), N, nb, nb, kc, 64, Qt); bc::pack_tiles(S.data(), N, nb, nb, kc, 128, Lt);
  std::vector<uint16_t> lpop((size_t)nLT * 128, 0xFFFF); std::vector<int> bmin(nLT, 1 << 20), ra((size_t)nQT * 64, 1 << 30);
  double popsum = 0;
  for (long i = 0; i < N; i++) { lpop[i] = pop0[perm[i]]; bmin[i >> 7] = std::min(bmin[i >> 7], (int)lpop[i]); ra[i] = HAM ? (int)lpop[i] - hamT : num * (int)lpop[i]; popsum += lpop[i]; }
  printf("loaded %ld x %d-bit fingerprints (mean popcount %.1f, min %d, max %d), sorted + packed in %.1f s\n", N, K, popsum / N, (int)lpop[0], (int)lpop[N - 1], now() - t0);
  // ---- GPU workers
  int nChunks = (nLT + chunk - 1) / chunk; std::atomic<int> next(nChunks - 1); std::mutex mu;
  std::vector<BcHit> hits; unsigned long long total = 0, overflowChunks = 0; std::atomic<long> doneTiles(0);
  double tStart = 0; std::atomic<int> ready(0);
  std::vector<double> gpuBusy(gpus.size(), 0);
  auto worker = [&](int gi) {
    CK(cudaSetDevice(gpus[gi]));
    BcParams p{}; p.qry = up(Qt); const uint8_t* dLib = up(Lt); const uint16_t* dPop = up(lpop); const int* dBmin = up(bmin); p.qRa = up(ra);
    BcHit* dOut; unsigned long long* dCnt; CK(cudaMalloc(&dOut, cap * sizeof(BcHit))); CK(cudaMalloc(&dCnt, 8));
    p.out = dOut; p.outCount = dCnt; p.outCap = cap; p.nQ = N; p.nQTiles = nQT; p.kc = kc; p.LG = bc::pick_LG(kc, W, LGcap); p.alpha = HAM ? 2 : num + den; p.beta = HAM ? 1 : num; p.triangular = 1;
    std::vector<BcHit> local(cap);
    ready++; while (ready.load() < (int)gpus.size()) std::this_thread::yield();
    if (gi == 0) tStart = now();
    while (tStart == 0) std::this_thread::yield();
    while (true) {
      int c = next.fetch_sub(1); if (c < 0) break;
      int tl0 = c * chunk, ntl = std::min(chunk, nLT - tl0);
      p.lib = dLib + (size_t)tl0 * kc * 4096; p.libPop = dPop + (size_t)tl0 * 128; p.tileBmin = dBmin + tl0; p.nLibTiles = ntl;
      p.libIdx0 = (long)tl0 * 128; p.nLib = std::min((long)ntl * 128, N - p.libIdx0);
      double tc = now(); CK(cudaMemset(dCnt, 0, 8)); CK((W == 1 ? bc_launch<BC_THRESH>(p, 1) : bc_launch<BC_THRESH>(p, W))); CK(cudaDeviceSynchronize());
      unsigned long long cnt; CK(cudaMemcpy(&cnt, dCnt, 8, cudaMemcpyDeviceToHost)); size_t got = std::min<size_t>(cnt, cap);
      if (got) CK(cudaMemcpy(local.data(), dOut, got * sizeof(BcHit), cudaMemcpyDeviceToHost));
      gpuBusy[gi] += now() - tc;
      std::lock_guard<std::mutex> lk(mu); total += cnt; if (cnt > cap) overflowChunks++; hits.insert(hits.end(), local.begin(), local.begin() + got);
      long dt = doneTiles.fetch_add(ntl) + ntl;
      static double lastPrint = 0; if (nChunks > 8 && now() - lastPrint > 5) { lastPrint = now(); fprintf(stderr, "\r  chunk %d (gpu %d): %llu hits, %.2f s | %ld/%d lib tiles | %.0f s elapsed   ", c, gpus[gi], cnt, now() - tc, dt, nLT, now() - tStart); }
    }
  };
  std::vector<std::thread> th; for (size_t g = 0; g < gpus.size(); g++) th.emplace_back(worker, (int)g); for (auto& t : th) t.join();
  double sec = now() - tStart; double pairs = (double)N * (N - 1) / 2;
  if (nChunks > 8) fprintf(stderr, "\n");
  printf("ALL-PAIRS: N=%ld K=%d %s (num=%d den=%d)  GPUs=%zu  time %.3f s  pairs %.4e  -> %.4e pairs/s (%.4e per GPU)  hits=%llu  stored=%zu  overflowed_chunks=%llu\n",
         N, K, HAM ? ("Hamming<=" + std::to_string(hamT)).c_str() : "Tanimoto>=num/den", num, den, gpus.size(), sec, pairs, pairs / sec, pairs / sec / gpus.size(), total, hits.size(), overflowChunks);
  // similarity histogram of hits
  if (HAM) { std::vector<long> hist(hamT + 1, 0); for (auto& h : hits) hist[lpop[h.q] + lpop[h.l] - 2 * h.c]++;
    printf("hit histogram (Hamming distance : count):"); for (int b = 0; b <= hamT; b++) printf(" %d:%ld", b, hist[b]); printf("\n"); }
  else { std::vector<long> hist(21, 0); for (auto& h : hits) { int u = lpop[h.q] + lpop[h.l] - h.c; double s = u ? (double)h.c / u : 1.0; hist[std::min(20, (int)(s * 20))]++; }
    printf("hit histogram (Tanimoto bin : count):"); for (int b = 0; b <= 20; b++) if (hist[b]) printf("  [%.2f%s : %ld", b / 20.0, b == 20 ? "]" : ",+0.05)", hist[b]); printf("\n"); }
  int rc = 0;
  auto tanOK = [&](long i, long j, int& c) { c = bc::and_popcnt(&S[i * nb], &S[j * nb], nb); return HAM ? (lpop[i] + lpop[j] - 2 * c <= hamT) : ((long)c * (num + den) >= (long)num * (lpop[i] + lpop[j])); };
  if (atoi(arg("verify", "0").c_str())) {  // complete CPU reference
    double tv = now(); std::vector<std::vector<BcHit>> per(omp_get_max_threads());
#pragma omp parallel for schedule(dynamic, 64)
    for (long i = 0; i < N; i++) { auto& v = per[omp_get_thread_num()]; for (long j = i + 1; j < N; j++) { int c; if (tanOK(i, j, c)) v.push_back(BcHit{(uint32_t)i, (uint32_t)j, c, 0}); } }
    std::vector<BcHit> ref; for (auto& v : per) ref.insert(ref.end(), v.begin(), v.end());
    auto cmp = [](const BcHit& a, const BcHit& b) { return a.q != b.q ? a.q < b.q : a.l < b.l; };
    std::sort(ref.begin(), ref.end(), cmp); std::vector<BcHit> got = hits; std::sort(got.begin(), got.end(), cmp);
    bool same = ref.size() == got.size(); for (size_t i = 0; same && i < ref.size(); i++) same = ref[i].q == got[i].q && ref[i].l == got[i].l && ref[i].c == got[i].c;
    printf("VERIFY (CPU brute force, %.1f s, %.3e pairs/s on %d threads): reference hits %zu, GPU hits %zu -> %s\n", now() - tv, pairs / (now() - tv), omp_get_max_threads(), ref.size(), got.size(), same ? "IDENTICAL" : "MISMATCH");
    rc |= !same;
  }
  long ns = atol(arg("sample", "0").c_str());
  if (ns > 0 && !overflowChunks) {  // random pairs: CPU decision must agree with membership in the GPU hit list; plus re-check every stored c of a hit sample
    std::vector<unsigned long long> hs(hits.size());
#pragma omp parallel for
    for (size_t i = 0; i < hits.size(); i++) hs[i] = ((unsigned long long)hits[i].q << 32) | hits[i].l;
    __gnu_parallel::sort(hs.begin(), hs.end());
    long bad = 0, pos = 0; uint64_t s = 0x9E3779B97F4A7C15ull;
    for (long t = 0; t < ns; t++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; long i = (s >> 8) % N; s ^= s << 13; s ^= s >> 7; s ^= s << 17; long j = (s >> 8) % N; if (i == j) continue; if (i > j) std::swap(i, j);
      int c; bool r = tanOK(i, j, c); bool g = std::binary_search(hs.begin(), hs.end(), ((unsigned long long)i << 32) | j); bad += r != g; pos += r; }
    long bad2 = 0, nh = std::min<long>(ns, hits.size());
    for (long t = 0; t < nh; t++) { const BcHit& h = hits[(size_t)t * hits.size() / nh]; int c; bool r = tanOK(h.q, h.l, c); bad2 += !(r && c == h.c && h.q < h.l); }
    printf("SAMPLE CHECK: %ld random pairs re-computed on CPU (%ld of them hits): %ld disagreements; %ld stored hits re-computed: %ld wrong -> %s\n", ns, pos, bad, nh, bad2, (bad || bad2) ? "MISMATCH" : "OK");
    rc |= (bad || bad2);
  }
  if (A.count("out")) { FILE* f = fopen(A["out"].c_str(), "wb"); for (auto& h : hits) { uint32_t a = perm[h.q], b = perm[h.l]; if (a > b) std::swap(a, b); int32_t c = HAM ? lpop[h.q] + lpop[h.l] - 2 * h.c : h.c; fwrite(&a, 4, 1, f); fwrite(&b, 4, 1, f); fwrite(&c, 4, 1, f); } fclose(f); }
  if (A.count("csv")) { FILE* f = fopen(A["csv"].c_str(), "a"); fprintf(f, "%s,%ld,%d,%s%d/%d,%zu,%d,%d,%.3f,%.4e,%.4e,%llu,%llu\n", argv[1], N, K, HAM ? ("ham<=" + std::to_string(hamT) + " ").c_str() : "tanimoto>=", num, den, gpus.size(), W, bc::pick_LG(kc, W, LGcap), sec, pairs, pairs / sec, total, overflowChunks); fclose(f); }
  return rc;
}
