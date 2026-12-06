// usage: lsh_baseline <hashes.bin> <N> <T> <L> <b> <threads> <truth_pairs.bin> [seed=1] [cap=0] [out_pairs.bin]
//
// Classic bit-sampling multi-table LSH for 256-bit Hamming space (Indyk-Motwani), CPU baseline for the image-dedup app.
//   hashes.bin : N x 32 bytes (bit k at byte k/8, bit k%8), e.g. phash.cpp output. Only the first N rows are read.
//   truth      : 12-byte records {uint32 i, uint32 j (i<j), int32 hamming}; pairs with hamming <= T are the ground truth.
// For each table l = 0..L-1: draw b distinct bit positions from 1..255 (bit 0 is the pHash DC bit and is always 0, so it
// carries no information) with std::mt19937_64(seed*1000003 + l); key = those b bits; parallel LSD-radix-sort (key,row) to form
// buckets; permute the hashes into bucket order (sequential access); enumerate every pair inside every bucket and verify
// it exactly with 4x popcnt (XOR); pairs with d <= T are collected per thread, and at the end all found pairs are sorted
// and deduplicated (the same pair is usually found by several tables).
// Huge buckets: by default (cap=0) NOTHING is capped, i.e. the baseline is exact LSH semantics; large buckets are split
// into row-ranges so all threads share the s^2/2 work (load balance), and the biggest bucket is reported. With cap>0,
// any bucket larger than cap is recursively sub-bucketed by 8 further random bits (drawn per table, disjoint from the
// table's b bits) until it is <= cap or all 255 bits are used; this bounds the quadratic cost but can lose pairs that
// differ in the extra bits (it is equivalent to using a longer key for that bucket only). The number of split buckets is
// reported. Candidates = number of pairs verified (summed over tables, including repeats across tables).
// Timing ("seconds") covers bucketing + candidate verification + final dedup, after the hash file is loaded.
// Output: a human-readable summary and one line "CSV,N,T,L,b,threads,seconds,candidates,found,truth,recall".
// If found pairs are not in the truth file they are counted ("found_not_in_truth": should be 0 if the truth is exact).
// build: `make` at the repository root (binary $BUILD/lsh_baseline)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <parallel/algorithm>
#include <tuple>
#include <iterator>
#include <omp.h>

struct H { uint64_t w[4]; };
static inline int ham(const H& a, const H& b) {
  return __builtin_popcountll(a.w[0] ^ b.w[0]) + __builtin_popcountll(a.w[1] ^ b.w[1]) +
         __builtin_popcountll(a.w[2] ^ b.w[2]) + __builtin_popcountll(a.w[3] ^ b.w[3]);
}
static inline int getbit(const H& h, int k) { return (h.w[k >> 6] >> (k & 63)) & 1; }  // little-endian bytes: bit k
struct KR { uint64_t key; uint32_t row; bool operator<(const KR& o) const { return key < o.key || (key == o.key && row < o.row); } };
struct Item { uint32_t beg, end, lo, hi; };  // bucket [beg,end) in sorted order; outer rows [lo,hi)

// Parallel stable LSD radix sort by key (8-bit digits, ceil(bits/8) passes). Input rows are in increasing order, so
// each bucket ends up sorted by row id.
static void radix_sort(std::vector<KR>& a, std::vector<KR>& tmp, int bits) {
  const long n = a.size(); int nt = omp_get_max_threads();
  std::vector<long> cnt((size_t)nt * 256);
  for (int sh = 0; sh < bits; sh += 8) {
#pragma omp parallel num_threads(nt)
    {
      int t = omp_get_thread_num(); long lo = n * t / nt, hi = n * (t + 1) / nt; long* c = &cnt[(size_t)t * 256];
      std::fill(c, c + 256, 0);
      for (long i = lo; i < hi; i++) c[(a[i].key >> sh) & 255]++;
#pragma omp barrier
#pragma omp single
      { long s = 0; for (int d = 0; d < 256; d++) for (int u = 0; u < nt; u++) { long x = cnt[(size_t)u * 256 + d]; cnt[(size_t)u * 256 + d] = s; s += x; } }
      for (long i = lo; i < hi; i++) tmp[c[(a[i].key >> sh) & 255]++] = a[i];
    }
    a.swap(tmp);
  }
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  if (argc < 8) { fprintf(stderr, "usage: %s hashes.bin N T L b threads truth_pairs.bin [seed=1] [cap=0] [out_pairs.bin]\n", argv[0]); return 1; }
  const char* hpath = argv[1]; long N = atol(argv[2]); int T = atoi(argv[3]); int L = atoi(argv[4]); int B = atoi(argv[5]);
  int threads = atoi(argv[6]); const char* tpath = argv[7]; uint64_t seed = argc > 8 ? strtoull(argv[8], 0, 10) : 1;
  long cap = argc > 9 ? atol(argv[9]) : 0; const char* opath = argc > 10 ? argv[10] : nullptr;
  if (B < 1 || B > 64 || L < 1 || N < 2 || N > 0xFFFFFFFFL) { fprintf(stderr, "bad args (1<=b<=64, L>=1, 2<=N<2^32)\n"); return 1; }
  omp_set_num_threads(threads);

  std::vector<H> h(N);
  { FILE* f = fopen(hpath, "rb"); if (!f) { perror(hpath); return 1; }
    size_t got = fread(h.data(), 32, N, f); fclose(f);
    if ((long)got != N) { fprintf(stderr, "hash file has only %zu rows < N=%ld\n", got, N); return 1; } }
  std::vector<uint64_t> truth;
  { FILE* f = fopen(tpath, "rb"); if (!f) { perror(tpath); return 1; }
    uint32_t r[3]; long bad = 0;
    while (fread(r, 12, 1, f) == 1) {
      if ((int32_t)r[2] > T) continue;
      if (r[1] >= (uint64_t)N || r[0] >= r[1]) { bad++; continue; }
      truth.push_back((uint64_t)r[0] << 32 | r[1]);
    }
    fclose(f); std::sort(truth.begin(), truth.end()); truth.erase(std::unique(truth.begin(), truth.end()), truth.end());
    if (bad) fprintf(stderr, "warning: %ld truth records out of range / not i<j (ignored)\n", bad); }

  double t0 = now();
  std::vector<KR> kr(N), tmp(N); std::vector<H> hp(N);
  std::vector<std::vector<uint64_t>> found(threads);
  long long cand = 0; long maxbucket = 0, splits = 0; double tsort = 0, tver = 0;
  for (int l = 0; l < L; l++) {
    double ta = now();
    std::mt19937_64 rng(seed * 1000003ULL + l);
    std::vector<int> perm(255); std::iota(perm.begin(), perm.end(), 1); std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> bits(perm.begin(), perm.begin() + B), extra(perm.begin() + B, perm.end());
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) {
      uint64_t k = 0; for (int q = 0; q < B; q++) k |= (uint64_t)getbit(h[i], bits[q]) << q;
      kr[i].key = k; kr[i].row = (uint32_t)i;
    }
    radix_sort(kr, tmp, B);
    // bucket boundaries (parallel scan: each thread owns the buckets that START in its slice of the sorted array)
    const long CH = 1 << 20;  // big buckets are split into row ranges of ~CH pairs each (load balance)
    std::vector<std::vector<Item>> titems(threads);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> tbig(threads);
    std::vector<long> tmaxb(threads, 0); std::vector<long long> tcand(threads, 0);
    auto emit = [&](std::vector<Item>& items, uint32_t s, uint32_t e, long& mb, long long& cc) {
      long sz = e - s; mb = std::max(mb, sz); cc += (long long)sz * (sz - 1) / 2;
      if ((long long)sz * sz / 2 <= CH) { items.push_back({s, e, s, e}); return; }
      uint32_t lo = s;
      while (lo < e) {  // rows near the start have more partners; pick hi so that the range has ~CH pairs
        long long acc = 0; uint32_t hi = lo; while (hi < e && acc < CH) { acc += e - hi - 1; hi++; }
        items.push_back({s, e, lo, hi}); lo = hi;
      }
    };
#pragma omp parallel num_threads(threads)
    {
      int t = omp_get_thread_num(); long lo = N * t / threads, hi = N * (t + 1) / threads;
      long s = lo; while (s > 0 && s < hi && kr[s].key == kr[s - 1].key) s++;  // skip a bucket owned by the previous thread
      while (s < hi) {
        long e = s + 1; while (e < N && kr[e].key == kr[s].key) e++;
        if (e - s >= 2) {
          if (cap > 0 && e - s > cap) tbig[t].push_back({(uint32_t)s, (uint32_t)e});
          else emit(titems[t], s, e, tmaxb[t], tcand[t]);
        }
        s = e;
      }
    }
    std::vector<Item> items; long long tablecand = 0;
    for (int t = 0; t < threads; t++) { items.insert(items.end(), titems[t].begin(), titems[t].end()); tablecand += tcand[t]; maxbucket = std::max(maxbucket, tmaxb[t]); }
    // optional: oversized buckets (> cap) are recursively refined by 8 extra random bits at a time (serial; rare)
    for (int t = 0; t < threads; t++)
      for (auto [s0, e0] : tbig[t]) {
        splits++;
        std::vector<std::tuple<uint32_t, uint32_t, int>> st{{s0, e0, 0}};
        while (!st.empty()) {
          auto [bs, be, used] = st.back(); st.pop_back();
          if ((long)(be - bs) <= cap || used >= (int)extra.size()) { if (be - bs >= 2) emit(items, bs, be, maxbucket, tablecand); continue; }
          int nb = std::min(8, (int)extra.size() - used);
          for (uint32_t x = bs; x < be; x++) {
            uint64_t k = 0; for (int q = 0; q < nb; q++) k |= (uint64_t)getbit(h[kr[x].row], extra[used + q]) << q;
            kr[x].key = k;  // overwrite: the outer key is equal inside the bucket anyway
          }
          std::sort(kr.begin() + bs, kr.begin() + be);
          for (uint32_t a = bs; a < be;) { uint32_t c = a + 1; while (c < be && kr[c].key == kr[a].key) c++; if (c - a >= 2) st.push_back({a, c, used + nb}); a = c; }
        }
      }
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) hp[i] = h[kr[i].row];
    cand += tablecand;
    double tb = now(); tsort += tb - ta;
#pragma omp parallel
    {
      auto& out = found[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 16)
      for (long it = 0; it < (long)items.size(); it++) {
        const Item I = items[it];
        for (uint32_t a = I.lo; a < I.hi; a++) {
          const H ha = hp[a];
          for (uint32_t c = a + 1; c < I.end; c++)
            if (ham(ha, hp[c]) <= T) {
              uint32_t x = kr[a].row, y = kr[c].row; if (x > y) std::swap(x, y);
              out.push_back((uint64_t)x << 32 | y);
            }
        }
      }
      std::sort(out.begin(), out.end()); out.erase(std::unique(out.begin(), out.end()), out.end());  // per-thread dedup keeps memory bounded
    }
    tver += now() - tb;
  }
  std::vector<uint64_t> all;
  for (auto& v : found) all.insert(all.end(), v.begin(), v.end());
  __gnu_parallel::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());
  double secs = now() - t0;

  std::vector<uint64_t> inter, extra;
  std::set_intersection(all.begin(), all.end(), truth.begin(), truth.end(), std::back_inserter(inter));
  std::set_difference(all.begin(), all.end(), truth.begin(), truth.end(), std::back_inserter(extra));
  double recall = truth.empty() ? 1.0 : (double)inter.size() / truth.size();
  printf("N=%ld T=%d L=%d b=%d threads=%d seed=%llu cap=%ld\n", N, T, L, B, threads, (unsigned long long)seed, cap);
  printf("seconds=%.3f (bucketing %.3f, verify %.3f)  candidates=%lld  max_bucket=%ld  split_buckets=%ld\n", secs, tsort, tver, cand, maxbucket, splits);
  printf("found=%zu truth=%zu found_in_truth=%zu found_not_in_truth=%zu recall=%.4f\n", all.size(), truth.size(), inter.size(), extra.size(), recall);
  for (size_t q = 0; q < extra.size() && q < 10; q++) printf("  not-in-truth: %u %u d=%d\n", (uint32_t)(extra[q] >> 32), (uint32_t)extra[q], ham(h[extra[q] >> 32], h[(uint32_t)extra[q]]));
  printf("CSV,%ld,%d,%d,%d,%d,%.3f,%lld,%zu,%zu,%.4f\n", N, T, L, B, threads, secs, cand, inter.size(), truth.size(), recall);
  if (opath) {
    FILE* f = fopen(opath, "wb");
    for (uint64_t p : all) { uint32_t r[3] = {(uint32_t)(p >> 32), (uint32_t)p, (uint32_t)ham(h[p >> 32], h[(uint32_t)p])}; fwrite(r, 12, 1, f); }
    fclose(f);
  }
  return 0;
}
