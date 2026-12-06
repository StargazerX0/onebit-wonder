// Robotics experiment: exact brute-force ORB matching of a query frame against EVERY descriptor of a map
// (relocalization / loop closure / place recognition), on the 1-bit tensor core. No vocabulary tree, no approximation.
//   map     = all 256-bit ORB descriptors of frames [0, S)
//   queries = descriptors of frames [S+gap, end)
//   per query descriptor: exact Hamming top-2 in the whole map (engine top-k, K = 256 = one wgmma) ->
//   keep matches with d1 <= maxdist (and d1 < ratio*d2 if ratio > 0) -> one vote for the map frame of the match
//   (votes are also accumulated over a +-win frame window) -> best map frame = most votes.
// usage: orb_reloc desc.bin frame.u32 S [gap=100] [gpu=0] [maxdist=50] [ratio=0] [win=0] [fbatch=64] [out=result.tsv]
//                  [ref=bf_top2.bin] [latency=200] [csv=...] [radius=1]
//   desc.bin: n x 32 bytes (frame by frame), frame.u32: n frame ids.  out: query_frame best_map_frame votes second_votes n_desc n_matches
//   ref: records (uint32 qrow, uint32 mrow1, int32 d1, uint32 mrow2, int32 d2) from the CPU brute force (rows = rows of desc.bin)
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
template <typename T> T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static std::vector<uint8_t> readall(const char* fn) { FILE* f = fopen(fn, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", fn); exit(1); } fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); std::vector<uint8_t> v(n); if (fread(v.data(), 1, n, f) != (size_t)n) exit(1); fclose(f); return v; }

int main(int argc, char** argv) {
  if (argc < 4) { printf("usage: %s desc.bin frame.u32 S [gap=100] [gpu=0] [maxdist=50] [ratio=0] [win=0] [fbatch=64] [out=..] [ref=..] [latency=200] [csv=..] [radius=1]\n", argv[0]); return 1; }
  std::map<std::string, std::string> A; for (int i = 4; i < argc; i++) { std::string s = argv[i]; size_t e = s.find('='); if (e != std::string::npos) A[s.substr(0, e)] = s.substr(e + 1); }
  auto arg = [&](const char* k, const char* d) { return A.count(k) ? A[k] : std::string(d); };
  const int S = atoi(argv[3]), gap = atoi(arg("gap", "100").c_str()), maxdist = atoi(arg("maxdist", "50").c_str()), win = atoi(arg("win", "0").c_str()), fbatch = atoi(arg("fbatch", "64").c_str());
  const double ratio = atof(arg("ratio", "0").c_str()); CK(cudaSetDevice(atoi(arg("gpu", "0").c_str())));
  std::vector<uint8_t> desc = readall(argv[1]), fr8 = readall(argv[2]); const long n = desc.size() / 32; const uint32_t* frame = (const uint32_t*)fr8.data();
  if ((long)(fr8.size() / 4) != n) { fprintf(stderr, "size mismatch\n"); return 1; }
  const int nFrames = frame[n - 1] + 1; std::vector<long> fbeg(nFrames + 1, n); for (long i = n - 1; i >= 0; i--) fbeg[frame[i]] = i; for (int f = nFrames - 1; f >= 0; f--) if (fbeg[f] > fbeg[f + 1]) fbeg[f] = fbeg[f + 1];
  const long N = fbeg[std::min(S, nFrames)]; const int q0f = std::min(S + gap, nFrames); const long Q0 = fbeg[q0f], Q = n - Q0;
  // ---- map: sort by popcount, pack (the "index": none)
  double tb = now(); const int kc = 1; const size_t nb = 32;
  std::vector<uint16_t> pop0(N); for (long i = 0; i < N; i++) pop0[i] = bc::popcnt_bytes(&desc[i * 32], 32);
  std::vector<uint32_t> perm(N); { std::vector<long> cnt(258, 0); for (long i = 0; i < N; i++) cnt[pop0[i] + 1]++; for (int p = 0; p <= 256; p++) cnt[p + 1] += cnt[p]; for (long i = 0; i < N; i++) perm[cnt[pop0[i]]++] = i; }
  std::vector<uint8_t> Sd((size_t)N * nb); for (long i = 0; i < N; i++) memcpy(&Sd[i * nb], &desc[(size_t)perm[i] * nb], nb);
  std::vector<uint8_t> Lt; bc::pack_tiles(Sd.data(), N, nb, nb, kc, 128, Lt);
  const int nLT = (N + 127) / 128; std::vector<uint16_t> lpop((size_t)nLT * 128, 0xFFFF); std::vector<int> bmin(nLT, 1 << 20);
  for (long i = 0; i < N; i++) { lpop[i] = pop0[perm[i]]; bmin[i >> 7] = std::min(bmin[i >> 7], (int)lpop[i]); }
  BcParams p{}; p.lib = up(Lt); p.libPop = up(lpop); p.tileBmin = up(bmin); p.nLib = N; p.nLibTiles = nLT; p.kc = kc; p.LG = bc::pick_LG(kc, 1, 2);
  CK(cudaDeviceSynchronize()); const double prep = now() - tb;
  printf("map: frames [0,%d) = %ld descriptors; queries: frames [%d,%d) = %ld descriptors (%.0f per frame); map prep (sort+pack+upload) %.2f s, no index\n", S, N, q0f, nFrames, Q, (double)Q / std::max(1, nFrames - q0f), prep);
  // ---- buffers
  const int k = 2, cap = bc_topk_cap(k); long maxq = 0; for (int f0 = q0f; f0 < nFrames; f0 += fbatch) maxq = std::max(maxq, fbeg[std::min(nFrames, f0 + fbatch)] - fbeg[f0]);
  const long nQTmax = (maxq + 63) / 64; uint8_t* d_qt; unsigned long long *d_buf, *d_thr; unsigned int *d_cnt, *d_ovf; int* d_ra;
  CK(cudaMalloc(&d_qt, nQTmax * 2048)); CK(cudaMalloc(&d_buf, (size_t)maxq * cap * 8)); CK(cudaMalloc(&d_thr, maxq * 8)); CK(cudaMalloc(&d_cnt, maxq * 4)); CK(cudaMalloc(&d_ovf, 4)); CK(cudaMalloc(&d_ra, nQTmax * 64 * 4));
  unsigned long long* hbuf; CK(cudaMallocHost(&hbuf, (size_t)maxq * cap * 8)); uint8_t* hq; CK(cudaMallocHost(&hq, nQTmax * 2048));
  std::vector<uint32_t> m1(Q), m2(Q); std::vector<int16_t> d1(Q), d2(Q);
  // one batch of query frames [f0, f1): pack queries, exact top-2, copy back, decode. returns seconds
  const int radius = !A.count("radius") ? -1 : (ratio > 0 ? (int)(maxdist / ratio) + 1 : maxdist); /* radius-bounded search is opt-in (radius=1): slower on real maps, see docs/negative_results.md */ std::vector<int> qpop; long nFallback = 0;
  auto run = [&](int f0, int f1, bool store) {
    const long qa = fbeg[f0], nq = fbeg[f1] - qa; if (nq <= 0) return 0.0; double t0 = now();
    const size_t qbytes = (size_t)((nq + 63) / 64) * 2048; memset(hq, 0, qbytes);   // serial pack into BGMMA query-tile order (K=256: two 16-byte halves)
    for (long v = 0; v < nq; v++) { const uint8_t* sv = &desc[(size_t)(qa + v) * 32]; uint8_t* dst = hq + (v / 64) * 2048 + ((v % 64) / 8) * 256 + (v % 8) * 16; memcpy(dst, sv, 16); memcpy(dst + 128, sv + 16, 16); }
    CK(cudaMemcpy(d_qt, hq, qbytes, cudaMemcpyHostToDevice)); p.qry = d_qt; p.nQ = nq; p.nQTiles = (nq + 63) / 64;
    // radius-bounded exact top-2: only neighbours within R matter for the match test (d1 <= maxdist, d1 < ratio*d2), so the
    // bound starts at R instead of infinity and the whole map is scanned in two rounds. Overflow -> plain top-k (no radius).
    qpop.resize(nq); for (long q = 0; q < nq; q++) qpop[q] = bc::popcnt_bytes(&desc[(size_t)(qa + q) * 32], 32);
    unsigned ovf = radius >= 0 ? bc_topk(p, k, cap, d_buf, d_thr, d_cnt, d_ra, d_ovf, 1, qpop.data(), radius, std::max(1, ((nLT + p.LG - 1) / p.LG) / 4)) : 1;
    if (ovf) { if (radius >= 0) nFallback++; ovf = bc_topk(p, k, cap, d_buf, d_thr, d_cnt, d_ra, d_ovf); if (ovf) { fprintf(stderr, "top-k overflow (%u queries)\n", ovf); exit(3); } }
    CK(cudaMemcpy2D(hbuf, k * 8, d_buf, (size_t)cap * 8, k * 8, nq, cudaMemcpyDeviceToHost));  // only the k best keys of every query
    if (store)
      for (long q = 0; q < nq; q++) { const int pq = qpop[q]; const unsigned long long a = hbuf[(size_t)q * k], b = hbuf[(size_t)q * k + 1];
        const bool va = a != ~0ull, vb = b != ~0ull;  // ~0 = no (further) neighbour within the radius
        m1[qa - Q0 + q] = va ? perm[(uint32_t)a] : 0xFFFFFFFFu; d1[qa - Q0 + q] = va ? pq + (int)(a >> 32) - BC_KEY_BIAS : 999; m2[qa - Q0 + q] = vb ? perm[(uint32_t)b] : 0xFFFFFFFFu; d2[qa - Q0 + q] = vb ? pq + (int)(b >> 32) - BC_KEY_BIAS : 999; }
    return now() - t0; };
  std::vector<int> votes; auto vote = [&](int f, int& best, int& bv, int& sv, int& nm) {  // voting for one query frame (host)
    votes.assign(S, 0); nm = 0; for (long q = fbeg[f]; q < fbeg[f + 1]; q++) { const long i = q - Q0; if (d1[i] <= maxdist && (ratio <= 0 || d1[i] < ratio * d2[i])) { votes[frame[m1[i]]]++; nm++; } }
    best = -1; bv = 0; sv = 0; int acc = 0; for (int g = 0; g <= win && g < S; g++) acc += votes[g];
    for (int g = 0; g < S; g++) { if (g > 0) { if (g + win < S) acc += votes[g + win]; if (g - win - 1 >= 0) acc -= votes[g - win - 1]; } if (acc > bv) { sv = bv; bv = acc; best = g; } else if (acc > sv) sv = acc; } };
  // ---- throughput mode: all query frames, fbatch frames per launch
  run(q0f, std::min(nFrames, q0f + fbatch), false);  // warm-up
  double tAll = now(), tGpu = 0; for (int f0 = q0f; f0 < nFrames; f0 += fbatch) tGpu += run(f0, std::min(nFrames, f0 + fbatch), true);
  FILE* out = A.count("out") ? fopen(A["out"].c_str(), "w") : nullptr; if (out) fprintf(out, "query_frame\tbest_map_frame\tvotes\tsecond_votes\tn_desc\tn_matches\n");
  double tv = now(); for (int f = q0f; f < nFrames; f++) { int best, bv, sv, nm; vote(f, best, bv, sv, nm); if (out) fprintf(out, "%d\t%d\t%d\t%d\t%ld\t%d\n", f, best, bv, sv, fbeg[f + 1] - fbeg[f], nm); }
  tv = now() - tv; tAll = now() - tAll; if (out) fclose(out); const int nqf = nFrames - q0f;
  printf("search radius %d (%ld batches fell back to unbounded top-k)\n", radius, nFallback); printf("throughput mode (%d frames per launch): %d query frames, %ld x %ld = %.3e exact Hamming comparisons in %.3f s (matching %.3f s + voting %.3f s) -> %.3f ms per frame, %.0f frames/s, %.3e comparisons/s\n",
         fbatch, nqf, Q, N, (double)Q * N, tAll, tGpu, tv, tAll * 1e3 / nqf, nqf / tAll, (double)Q * N / tGpu);
  // ---- latency mode: one frame per launch
  const int nl = std::min(nqf, atoi(arg("latency", "200").c_str())); double lat = 0, worst = 0; std::vector<double> ls;
  for (int i = 0; i < nl; i++) { const int f = q0f + (int)((long)i * nqf / nl); double t = now(); run(f, f + 1, true); int best, bv, sv, nm; vote(f, best, bv, sv, nm); t = now() - t; lat += t; worst = std::max(worst, t); ls.push_back(t); }
  std::sort(ls.begin(), ls.end()); if (nl) printf("latency mode (1 frame per launch, %d frames): mean %.3f ms, median %.3f ms, max %.3f ms per frame (pack + upload + exact top-2 vs %ld map descriptors + download + voting)\n", nl, lat * 1e3 / nl, ls[nl / 2] * 1e3, worst * 1e3, N);
  bool ok = true;
  if (A.count("ref")) {  // distances must be identical; indices compared where the CPU result is unambiguous (d1 < d2 strictly and the tie-free case)
    std::vector<uint8_t> r = readall(A["ref"].c_str()); const long nr = r.size() / 20; long badD = 0, badI = 0, cmpI = 0, used = 0;
    for (long i = 0; i < nr; i++) { uint32_t qrow, a, b; int32_t da, db; memcpy(&qrow, &r[i * 20], 4); memcpy(&a, &r[i * 20 + 4], 4); memcpy(&da, &r[i * 20 + 8], 4); memcpy(&b, &r[i * 20 + 12], 4); memcpy(&db, &r[i * 20 + 16], 4);
      if (qrow < Q0 || qrow >= n) continue; used++; const long j = qrow - Q0; if (radius >= 0) { /* beyond the radius the GPU reports either 'none' (999) or, after a fallback to the unbounded search, the true distance: both normalise to 999 */ const int g1 = d1[j] > radius ? 999 : d1[j], g2 = d2[j] > radius ? 999 : d2[j], c1 = da > radius ? 999 : da, c2 = db > radius ? 999 : db; if (g1 != c1 || g2 != c2) badD++; } else if (d1[j] != da || d2[j] != db) badD++; if (da < db && (radius < 0 || da <= radius)) { cmpI++; if (m1[j] != a) { int dd = 0; for (int x = 0; x < 32; x++) dd += __builtin_popcount(desc[(size_t)qrow * 32 + x] ^ desc[(size_t)m1[j] * 32 + x]); if (dd != da) badI++; } } }
    ok = badD == 0 && badI == 0; printf("check vs CPU brute-force top-2 (%ld query descriptors): %ld distance mismatches; nearest-neighbour id differs AND is not an equal-distance tie: %ld -> %s\n", used, badD, badI, ok ? "EXACT" : "FAIL");
  }
  if (A.count("csv")) { FILE* f = fopen(A["csv"].c_str(), "a"); fprintf(f, "%s,%d,%d,%ld,%ld,%d,%d,%.2f,%d,%.4f,%.4e,%.4f,%.4f,%d\n", argv[1], S, gap, N, Q, nqf, maxdist, ratio, fbatch, tAll * 1e3 / nqf, (double)Q * N / tGpu, nl ? lat * 1e3 / nl : 0, nl ? ls[nl / 2] * 1e3 : 0, ok ? 1 : 0); fclose(f); }
  return ok ? 0 : 1;
}
