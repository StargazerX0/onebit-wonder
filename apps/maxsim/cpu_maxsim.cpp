// Exhaustive binary (Hamming) ColBERT MaxSim on the CPU, Vespa-style: AVX-512 VPOPCNTDQ, OpenMP threads.
//
//   score(q, p) = sum_{i<32} max_{t in doc p} (128 - popcount(q_i XOR d_t))      (integer, 0..4096)
//   top-k per query, ordered by (score desc, pid asc)  -> compared element-exactly with ref_binary_top1000.bin
//
// Data: enc/msmarco_full/{doc_bits.bin (T x 16 B), doc_off.i64 (N+1), q_bits.bin (Nq x 32 x 16 B)}.
// Inner loop: the 32 query tokens (32 x 128 bit) live in 8 zmm registers (4 tokens each).  Per doc token the
// 128-bit code is broadcast to all four 128-bit lanes, XORed with the 8 query registers, VPOPCNTQ gives
// per-64-bit counts, the two halves of each 128-bit lane are added (shuffle + add), and a running VPMINUQ keeps
// min Hamming per query token.  One doc token costs 8 x (xor, popcnt, shuffle, add, min) = 40 vector ops for
// 32 (query token, doc token) pairs.  Docs are split into chunks of 2048 docs handed out dynamically to
// threads; each thread scores its chunk against all queries of the batch (chunk stays in L2) and keeps a
// private size-k heap per query; heaps are merged at the end.
//
// Build: g++ -O3 -march=native -mavx512f -mavx512vpopcntdq -fopenmp cpu_maxsim.cpp -o cpu_maxsim
// Run:   OMP_NUM_THREADS=32 ./cpu_maxsim ENC_DIR NQ [K=1000] [QBATCH=NQ]
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static std::vector<uint8_t> read_file(const std::string& path, size_t max_bytes = SIZE_MAX) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { perror(path.c_str()); exit(1); }
    struct stat st; fstat(fd, &st);
    size_t n = std::min((size_t)st.st_size, max_bytes);
    std::vector<uint8_t> buf(n);
    // parallel pread
    const size_t CH = 256ull << 20;
    size_t nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t c = 0; c < nch; c++) {
        size_t o = c * CH, e = std::min(n, o + CH);
        while (o < e) { ssize_t r = pread(fd, buf.data() + o, e - o, o); if (r <= 0) { perror("pread"); exit(1); } o += r; }
    }
    close(fd);
    return buf;
}

// key = score * 2^24 + (2^24 - 1 - pid): larger key = better (score desc, pid asc)
typedef int64_t Key;
static inline Key mk(int score, int64_t pid) { return ((Key)score << 24) + ((1 << 24) - 1 - pid); }

struct Heap {  // min-heap of the k best keys
    std::vector<Key> h; size_t k;
    explicit Heap(size_t k_) : k(k_) { h.reserve(k_); }
    inline Key thr() const { return h.size() < k ? INT64_MIN : h.front(); }
    inline void push(Key x) {
        if (h.size() < k) { h.push_back(x); std::push_heap(h.begin(), h.end(), std::greater<Key>()); }
        else if (x > h.front()) { std::pop_heap(h.begin(), h.end(), std::greater<Key>()); h.back() = x; std::push_heap(h.begin(), h.end(), std::greater<Key>()); }
    }
};

static inline int doc_score(const __m512i* Q, const uint8_t* d, int64_t nt) {
    __m512i m0 = _mm512_set1_epi64(255), m1 = m0, m2 = m0, m3 = m0, m4 = m0, m5 = m0, m6 = m0, m7 = m0;
    for (int64_t t = 0; t < nt; t++) {
        __m512i D = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(d + 16 * t)));
#define STEP(r, m) { __m512i p = _mm512_popcnt_epi64(_mm512_xor_si512(Q[r], D)); \
                     p = _mm512_add_epi64(p, _mm512_shuffle_epi32(p, (_MM_PERM_ENUM)0x4E)); m = _mm512_min_epu64(m, p); }
        STEP(0, m0) STEP(1, m1) STEP(2, m2) STEP(3, m3) STEP(4, m4) STEP(5, m5) STEP(6, m6) STEP(7, m7)
#undef STEP
    }
    __m512i s = _mm512_add_epi64(_mm512_add_epi64(_mm512_add_epi64(m0, m1), _mm512_add_epi64(m2, m3)),
                                 _mm512_add_epi64(_mm512_add_epi64(m4, m5), _mm512_add_epi64(m6, m7)));
    int64_t minsum = _mm512_reduce_add_epi64(s) / 2;   // each min appears twice (both 64-bit halves)
    return 32 * 128 - (int)minsum;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s ENC_DIR NQ [K] [QBATCH]\n", argv[0]); return 1; }
    std::string d = argv[1];
    int nq = atoi(argv[2]);
    int K = argc > 3 ? atoi(argv[3]) : 1000;
    int qbatch = argc > 4 ? atoi(argv[4]) : nq;
    int nthr = omp_get_max_threads();
    auto t0 = std::chrono::steady_clock::now();
    auto offb = read_file(d + "/doc_off.i64");
    const int64_t* off = (const int64_t*)offb.data();
    int64_t N = offb.size() / 8 - 1, T = off[N];
    auto bits = read_file(d + "/doc_bits.bin");
    if ((int64_t)bits.size() != T * 16) { fprintf(stderr, "size mismatch\n"); return 1; }
    auto qb = read_file(d + "/q_bits.bin", (size_t)nq * 32 * 16);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "loaded N=%ld T=%ld (%.1f GB) in %.1fs, threads=%d\n", (long)N, (long)T, T * 16 / 1e9, load_s, nthr);

    std::vector<__m512i> Qv((size_t)nq * 8);
    for (int q = 0; q < nq; q++)
        for (int r = 0; r < 8; r++) Qv[(size_t)q * 8 + r] = _mm512_loadu_si512(qb.data() + (size_t)q * 512 + r * 64);

    std::vector<std::vector<Key>> result(nq);
    const int64_t CH = 2048;
    int64_t nch = (N + CH - 1) / CH;
    auto ts = std::chrono::steady_clock::now();
    for (int q0 = 0; q0 < nq; q0 += qbatch) {
        int q1 = std::min(nq, q0 + qbatch), B = q1 - q0;
        std::vector<std::vector<Heap>> heaps(nthr);
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& H = heaps[tid];
            H.reserve(B); for (int b = 0; b < B; b++) H.emplace_back(K);
#pragma omp for schedule(dynamic, 1)
            for (int64_t c = 0; c < nch; c++) {
                int64_t p0 = c * CH, p1 = std::min(N, p0 + CH);
                for (int b = 0; b < B; b++) {
                    const __m512i* Q = &Qv[(size_t)(q0 + b) * 8];
                    Heap& h = H[b];
                    for (int64_t p = p0; p < p1; p++) {
                        int s = doc_score(Q, bits.data() + off[p] * 16, off[p + 1] - off[p]);
                        Key k = mk(s, p);
                        if (k > h.thr()) h.push(k);
                    }
                }
            }
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < B; b++) {
            std::vector<Key> all;
            for (int t = 0; t < nthr; t++) all.insert(all.end(), heaps[t][b].h.begin(), heaps[t][b].h.end());
            std::sort(all.begin(), all.end(), std::greater<Key>());
            all.resize(std::min((size_t)K, all.size()));
            result[q0 + b] = all;
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
    double la[3]; getloadavg(la, 3);

    // verify against the GPU reference
    auto ref = read_file(d + "/results/ref_binary_top1000.bin", (size_t)nq * 1000 * 8);
    const int32_t* R = (const int32_t*)ref.data();
    long bad = 0;
    for (int q = 0; q < nq; q++)
        for (int i = 0; i < std::min(K, 1000); i++) {
            Key k = result[q][i];
            int score = (int)(k >> 24); int64_t pid = (1 << 24) - 1 - (k & ((1 << 24) - 1));
            if (pid != R[((size_t)q * 1000 + i) * 2] || score != R[((size_t)q * 1000 + i) * 2 + 1]) bad++;
        }
    printf("{\"threads\": %d, \"nq\": %d, \"k\": %d, \"qbatch\": %d, \"search_s\": %.3f, \"qps\": %.4f, "
           "\"load_s\": %.1f, \"mismatches_vs_ref\": %ld, \"loadavg_end\": %.1f}\n",
           nthr, nq, K, qbatch, el, nq / el, load_s, bad, la[0]);
    return bad != 0;
}
