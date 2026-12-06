// minhash_lsh.cpp -- CPU MinHash-LSH (banding) near-duplicate baseline, OpenMP.
//
// This is the standard production pipeline (datatrove/FineWeb, SlimPajama/datasketch style):
//   band k uses MinHash columns [k*r, (k+1)*r) of the signature; the r values are hashed to a
//   64-bit bucket key; docs are sorted by key; every pair of docs sharing a bucket in >= 1 band is a
//   candidate. Production pipelines stop there (union-find over colliding pairs, no verification).
//   "verify" mode additionally estimates Jaccard from ALL 1024 MinHash values (fraction of equal
//   bins) for each distinct candidate and keeps pairs with estimate >= thr.
//
// Huge buckets (boilerplate, near-empty docs) would make all-pairs enumeration quadratic.
// Rule: a bucket of size s <= cap is fully enumerated (s(s-1)/2 pairs). A bucket with s > cap is
// "capped": only the s-1 star pairs (smallest row id, every other member) are emitted. This keeps
// the bucket connected for union-find clustering (what production dedup needs) but under-counts
// pairs; every capped bucket is logged (band, size, first rows) and the number of non-enumerated
// pairs is reported.
//
// Phases & timing:
//   load     : copy the first b*r columns of each row from the mmap'ed N x 1024 file into RAM
//              (an artefact of our 1024-wide file layout; reported separately, NOT in seconds_bucket)
//   bucket   : band-key hashing + per-band parallel sort + in-bucket pair enumeration
//              + cross-band dedup (parallel sort+unique)       -> seconds_bucket
//   verify   : est. Jaccard over all 1024 values per candidate -> seconds_verify
//   cluster  : union-find over candidate pairs / verified pairs (docs that would be removed)
//
// Output pairs (binary, little endian): records {uint32 i, uint32 j, float32 est_jaccard}, i < j,
// sorted by (i, j). In verify mode: pairs with est >= thr. In candidate mode (out= given): all
// distinct candidates with est = -1.
//
// Build: g++ -O3 -march=native -fopenmp minhash_lsh.cpp -o minhash_lsh
// Usage: minhash_lsh MINHASH_FILE N BANDS ROWS THREADS [verify] [thr=0.8] [cap=20000]
//                    [out=pairs.bin] [csv=results.csv] [capped_log=file]
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <parallel/algorithm>

static const int K = 1024;
static inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static inline uint64_t mum(uint64_t a, uint64_t b) { __uint128_t r = (__uint128_t)a * b; return (uint64_t)r ^ (uint64_t)(r >> 64); }
static inline uint64_t fmix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31);
}

static double loadavg1() { double l = -1; FILE* f = fopen("/proc/loadavg", "r"); if (f) { if (fscanf(f, "%lf", &l) != 1) l = -1; fclose(f); } return l; }
struct Capped { int band; uint32_t size; uint32_t first, second; };

static uint32_t uf_find(std::vector<uint32_t>& p, uint32_t x) {
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
}
static uint64_t removed_by_clustering(size_t N, const uint64_t* pairs, size_t n, const std::vector<uint8_t>* keep) {
    std::vector<uint32_t> p(N);
    for (size_t i = 0; i < N; i++) p[i] = (uint32_t)i;
    for (size_t k = 0; k < n; k++) {
        if (keep && !(*keep)[k]) continue;
        uint32_t a = uf_find(p, (uint32_t)(pairs[k] >> 32)), b = uf_find(p, (uint32_t)pairs[k]);
        if (a != b) { if (a < b) p[b] = a; else p[a] = b; }
    }
    uint64_t removed = 0;
    for (size_t i = 0; i < N; i++) removed += uf_find(p, (uint32_t)i) != i;   // non-root members are removed
    return removed;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s MINHASH_FILE N BANDS ROWS THREADS [verify] [thr=0.8] [cap=20000] [out=pairs.bin] [csv=file] [capped_log=file]\n", argv[0]);
        return 1;
    }
    const char* fn = argv[1]; size_t N = strtoull(argv[2], 0, 10);
    int B = atoi(argv[3]), R = atoi(argv[4]), T = atoi(argv[5]);
    bool verify = false; double thr = 0.8; uint64_t cap = 20000; std::string out, csv, caplog;
    for (int a = 6; a < argc; a++) {
        std::string s = argv[a];
        if (s == "verify") verify = true;
        else if (s.rfind("thr=", 0) == 0) thr = atof(s.c_str() + 4);
        else if (s.rfind("cap=", 0) == 0) cap = strtoull(s.c_str() + 4, 0, 10);
        else if (s.rfind("out=", 0) == 0) out = s.substr(4);
        else if (s.rfind("csv=", 0) == 0) csv = s.substr(4);
        else if (s.rfind("capped_log=", 0) == 0) caplog = s.substr(11);
        else { fprintf(stderr, "unknown arg %s\n", s.c_str()); return 1; }
    }
    if (B * R > K) { fprintf(stderr, "bands*rows > %d\n", K); return 1; }
    omp_set_num_threads(T);
    double load0 = loadavg1();
    int fd = open(fn, O_RDONLY); struct stat st; fstat(fd, &st);
    if ((size_t)st.st_size < N * K * 4) { fprintf(stderr, "file too small for N\n"); return 1; }
    const uint32_t* M = (const uint32_t*)mmap(nullptr, N * K * 4, PROT_READ, MAP_SHARED, fd, 0);
    if (M == MAP_FAILED) { perror("mmap"); return 1; }
    madvise((void*)M, N * K * 4, MADV_RANDOM);
    fprintf(stderr, "N=%zu bands=%d rows=%d (%d hashes) threads=%d mode=%s thr=%.3f cap=%lu loadavg1=%.1f\n", N, B, R, B * R, T, verify ? "verify" : "candidates", thr, cap, load0);

    // ---------------- load
    double t0 = now();
    const int W = B * R;
    std::vector<uint32_t> cols((size_t)N * W);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) memcpy(&cols[i * W], M + i * K, W * 4);
    double t_load = now() - t0;
    fprintf(stderr, "[load]    %.2f s (copy %d columns of %zu rows)\n", t_load, W, N);

    // ---------------- bucket
    double t1 = now();
    std::vector<std::pair<uint64_t, uint32_t>> kv(N);
    std::vector<std::vector<uint64_t>> tl(T);       // thread-local candidate pairs (all bands)
    std::vector<Capped> capped;
    uint64_t raw_pairs = 0, skipped_by_cap = 0, capped_members = 0;
    double t_hash = 0, t_sort = 0, t_enum = 0;
    uint64_t max_bucket = 0;
    for (int b = 0; b < B; b++) {
        double ta = now();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i++) {
            const uint32_t* v = &cols[i * W + b * R];
            uint64_t h = 0x9E3779B97F4A7C15ULL * (uint64_t)(b + 1);
            for (int k = 0; k < R; k += 2) {
                uint64_t x = v[k] | (k + 1 < R ? (uint64_t)v[k + 1] << 32 : 0ULL);
                h = mum(h ^ x, 0xa0761d6478bd642fULL + (uint64_t)k);
            }
            kv[i] = {fmix64(h), (uint32_t)i};
        }
        double tb = now(); t_hash += tb - ta;
        __gnu_parallel::sort(kv.begin(), kv.end());
        double tc = now(); t_sort += tc - tb;
        // split into T chunks aligned to bucket boundaries
        std::vector<size_t> bnd(T + 1);
        bnd[0] = 0; bnd[T] = N;
        for (int t = 1; t < T; t++) {
            size_t x = std::max(bnd[t - 1], N * t / T);
            while (x > 0 && x < N && kv[x].first == kv[x - 1].first) x++;
            bnd[t] = std::min(x, N);
        }
        uint64_t rp = 0, sk = 0, cm = 0, mb = 0;
        std::vector<std::vector<Capped>> tcap(T);
#pragma omp parallel num_threads(T) reduction(+ : rp, sk, cm) reduction(max : mb)
        {
            int t = omp_get_thread_num();
            auto& o = tl[t];
            for (size_t i = bnd[t]; i < bnd[t + 1];) {
                size_t j = i + 1;
                while (j < bnd[t + 1] && kv[j].first == kv[i].first) j++;
                uint64_t s = j - i;
                if (s > mb) mb = s;
                if (s >= 2) {
                    if (s <= cap) {
                        for (size_t x = i; x < j; x++)
                            for (size_t y = x + 1; y < j; y++) {
                                uint32_t a = kv[x].second, c = kv[y].second;   // sorted by (key, row) => a < c
                                o.push_back(((uint64_t)a << 32) | c);
                            }
                        rp += s * (s - 1) / 2;
                    } else {
                        uint32_t a = kv[i].second;
                        for (size_t y = i + 1; y < j; y++) o.push_back(((uint64_t)a << 32) | kv[y].second);
                        rp += s - 1; sk += s * (s - 1) / 2 - (s - 1); cm += s;
                        tcap[t].push_back({b, (uint32_t)s, kv[i].second, kv[i + 1].second});
                    }
                }
                i = j;
            }
        }
        for (auto& v : tcap) capped.insert(capped.end(), v.begin(), v.end());
        raw_pairs += rp; skipped_by_cap += sk; capped_members += cm; max_bucket = std::max(max_bucket, mb);
        t_enum += now() - tc;
    }
    std::vector<std::pair<uint64_t, uint32_t>>().swap(kv);
    double td = now();
    // cross-band dedup: concatenate thread-local vectors, parallel sort, unique
    std::vector<uint64_t> cand;
    {
        size_t tot = 0; std::vector<size_t> off(T + 1, 0);
        for (int t = 0; t < T; t++) { off[t + 1] = off[t] + tl[t].size(); }
        tot = off[T];
        cand.resize(tot);
#pragma omp parallel for schedule(dynamic, 1)
        for (int t = 0; t < T; t++) { memcpy(&cand[off[t]], tl[t].data(), tl[t].size() * 8); std::vector<uint64_t>().swap(tl[t]); }
    }
    __gnu_parallel::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    double t_dedup = now() - td;
    double t_bucket = now() - t1;
    size_t NC = cand.size();
    fprintf(stderr, "[bucket]  %.2f s  (key hash %.2f, sort %.2f, enumerate %.2f, cross-band dedup %.2f)\n", t_bucket, t_hash, t_sort, t_enum, t_dedup);
    fprintf(stderr, "          raw band-pairs=%lu distinct candidate pairs=%zu largest bucket=%lu\n", raw_pairs, NC, max_bucket);
    fprintf(stderr, "          capped buckets (size>%lu)=%zu, members=%lu, pairs NOT enumerated=%lu\n", cap, capped.size(), capped_members, skipped_by_cap);
    std::sort(capped.begin(), capped.end(), [](const Capped& a, const Capped& b) { return a.size > b.size; });
    for (size_t i = 0; i < std::min<size_t>(10, capped.size()); i++)
        fprintf(stderr, "            capped: band %d size %u rows %u,%u,...\n", capped[i].band, capped[i].size, capped[i].first, capped[i].second);
    if (!caplog.empty()) {
        FILE* f = fopen(caplog.c_str(), "w");
        fprintf(f, "band\tsize\tfirst_row\tsecond_row\n");
        for (auto& c : capped) fprintf(f, "%d\t%u\t%u\t%u\n", c.band, c.size, c.first, c.second);
        fclose(f);
    }

    // ---------------- verify
    double t_verify = 0; uint64_t kept = 0;
    std::vector<float> est;
    std::vector<uint8_t> keep;
    if (verify) {
        double tv = now();
        est.resize(NC); keep.resize(NC);
        madvise((void*)M, N * K * 4, MADV_NORMAL);
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : kept)
        for (size_t k = 0; k < NC; k++) {
            const uint32_t* a = M + (size_t)(cand[k] >> 32) * K;
            const uint32_t* c = M + (size_t)(uint32_t)cand[k] * K;
            int eq = 0;
            for (int x = 0; x < K; x += 16) {
                __m512i va = _mm512_loadu_si512(a + x), vc = _mm512_loadu_si512(c + x);
                eq += __builtin_popcount(_mm512_cmpeq_epi32_mask(va, vc));
            }
            float e = (float)eq / K;
            est[k] = e;
            keep[k] = e >= (float)thr;
            kept += keep[k];
        }
        t_verify = now() - tv;
        fprintf(stderr, "[verify]  %.2f s  pairs with est_J >= %.2f: %lu of %zu candidates (%.2f%%)\n", t_verify, thr, kept, NC, NC ? 100.0 * kept / NC : 0.0);
        // histogram of estimates among candidates
        uint64_t hist[11] = {0};
        for (size_t k = 0; k < NC; k++) hist[std::min(10, (int)(est[k] * 10))]++;
        fprintf(stderr, "          est_J histogram of candidates (0.1 bins):");
        for (int i = 0; i <= 10; i++) fprintf(stderr, " %lu", hist[i]);
        fprintf(stderr, "\n");
    }

    // ---------------- cluster (what dedup would remove)
    double tcl = now();
    uint64_t rem_c = removed_by_clustering(N, cand.data(), NC, nullptr);
    uint64_t rem_v = verify ? removed_by_clustering(N, cand.data(), NC, &keep) : 0;
    fprintf(stderr, "[cluster] %.2f s  docs removed (union-find, keep 1 per component): candidates=%lu (%.3f%%)", now() - tcl, rem_c, 100.0 * rem_c / N);
    if (verify) fprintf(stderr, " verified=%lu (%.3f%%)", rem_v, 100.0 * rem_v / N);
    fprintf(stderr, "\n");

    // ---------------- output
    if (!out.empty()) {
        double to = now();
        FILE* f = fopen(out.c_str(), "wb");
        if (!f) { perror("out"); return 1; }
        std::vector<char> buf(12 << 20); size_t bl = 0;
        for (size_t k = 0; k < NC; k++) {
            if (verify && !keep[k]) continue;
            uint32_t i = (uint32_t)(cand[k] >> 32), j = (uint32_t)cand[k]; float e = verify ? est[k] : -1.0f;
            memcpy(&buf[bl], &i, 4); memcpy(&buf[bl + 4], &j, 4); memcpy(&buf[bl + 8], &e, 4); bl += 12;
            if (bl == buf.size()) { fwrite(buf.data(), 1, bl, f); bl = 0; }
        }
        fwrite(buf.data(), 1, bl, f); fclose(f);
        fprintf(stderr, "[output]  %.2f s -> %s\n", now() - to, out.c_str());
    }
    if (!csv.empty()) {
        FILE* f = fopen(csv.c_str(), "a");
        fseek(f, 0, SEEK_END);
        if (ftell(f) == 0)
            fprintf(f, "N,bands,rows,threads,seconds_bucket,seconds_verify,candidate_pairs,pairs_ge_thr,capped_buckets,"
                       "threshold,cap,seconds_load,raw_band_pairs,pairs_not_enumerated_by_cap,largest_bucket,docs_removed_candidates,docs_removed_verified,loadavg1_start,loadavg1_end\n");
        fprintf(f, "%zu,%d,%d,%d,%.3f,%.3f,%zu,%s,%zu,%.2f,%lu,%.3f,%lu,%lu,%lu,%lu,%s,%.1f,%.1f\n", N, B, R, T, t_bucket, t_verify, NC,
                verify ? std::to_string(kept).c_str() : "", capped.size(), thr, cap, t_load, raw_pairs, skipped_by_cap, max_bucket, rem_c,
                verify ? std::to_string(rem_v).c_str() : "", load0, loadavg1());
        fclose(f);
    }
    return 0;
}
