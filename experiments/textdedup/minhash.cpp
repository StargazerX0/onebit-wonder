// minhash.cpp -- C4 shards -> 1-bit OPH MinHash signatures + standard 32-bit MinHash signatures.
//
// Per document:
//   1. JSON-decode the "text" field (full \uXXXX handling, surrogate pairs; lone surrogates and
//      invalid UTF-8 become U+FFFD).
//   2. Tokenise: word characters = ASCII [A-Za-z0-9] plus every non-ASCII code point that is NOT in a
//      fixed separator table (Latin-1 punctuation/symbols U+0080-00BF, U+00D7, U+00F7, General
//      Punctuation U+2000-206F, Supplemental Punctuation U+2E00-2E7F, CJK punctuation U+3000-303F,
//      U+FE10-FE1F, U+FE30-FE4F, U+FEFF, fullwidth ASCII punctuation, U+FFFD, surrogates).
//      Lower-casing: ASCII, Latin-1 (U+00C0-00DE except U+00D7), Greek U+0391-03A9, Cyrillic
//      U+0400-042F. (show_pair.py / textlib.py implement exactly the same table.)
//   3. 5-word shingles (consecutive, overlapping). Documents with < 5 words: one shingle made of
//      all their words (0 words -> one shingle of nothing). Counts are reported.
//   4. 64-bit shingle hash: each word is hashed with a wyhash-style 128-bit multiply-fold ("mum")
//      over 8-byte blocks; the 5 word hashes are folded in order with mum and the result is passed
//      through the splitmix64 / murmur3 fmix64 finaliser.
//   5. One Permutation Hashing, K = 1024 bins: bin = h >> 54 (top 10 bits), value = h & (2^54-1),
//      keep the minimum value per bin.
//   6. Empty bins are filled with the OPTIMAL DENSIFICATION of Shrivastava, "Optimal Densification
//      for Fast and Accurate Minwise Hashing", ICML 2017 (Alg. 2): for an empty bin i, probe
//      j = h(i, t) mod K for t = 1, 2, ... with a fixed (document-independent) universal hash until
//      j is a bin that was non-empty BEFORE densification, and copy its value. This makes
//      P[bin_i(A) == bin_i(B)] = J(A,B) for every bin (no rotation bias).
// Outputs (row-aligned, N rows, in shard/line order):
//   sig1bit_<tag>.bin  N x 128 bytes; bit k (byte k/8, bit k%8, LSB first) = value_k & 1
//   minhash_<tag>.u32  N x 1024 uint32 = low 32 bits of value_k
//   doc_index_<tag>.tsv  row, shard, line_in_shard, n_words, url
//   sig1bit_1M.bin  first 1,000,000 rows of sig1bit (if N >= 1M)
//   minhash_stats_<tag>.txt  corpus statistics (+ exact-duplicate signature counts)
//
// Build: g++ -O3 -march=native -fopenmp minhash.cpp -o minhash -lz
// Usage: minhash RAW_DIR OUT_DIR N THREADS NSHARDS [TAG]
#include <zlib.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <parallel/algorithm>

static const int K = 1024;
static const uint64_t VMASK = (1ULL << 54) - 1;

static inline uint64_t mum(uint64_t a, uint64_t b) {
    __uint128_t r = (__uint128_t)a * b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
}
static inline uint64_t fmix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static const uint64_t P0 = 0xa0761d6478bd642fULL, P1 = 0xe7037ed1a0b428dbULL,
                      P2 = 0x8ebc6af09c88c6e3ULL, P3 = 0x589965cc75374cc3ULL;

static inline uint64_t word_hash(const uint8_t* p, size_t n) {
    uint64_t h = P0 ^ (n * P1);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t x; memcpy(&x, p + i, 8); h = mum(x ^ P1, h ^ P2); }
    if (i < n) { uint64_t x = 0; memcpy(&x, p + i, n - i); h = mum(x ^ P3, h ^ P2); }
    return mum(h ^ P0, n ^ P3);
}
static uint64_t g_seed = 0;   // env MINHASH_SEED (default 0); changes the shingle hash and the probe sequence
static inline uint64_t shingle_hash(const uint64_t* w, int n) {
    uint64_t s = 0x2d358dccaa6c78a5ULL ^ (uint64_t)n ^ g_seed;
    for (int k = 0; k < n; k++) s = mum(s ^ w[k], P0 ^ ((uint64_t)(k + 1) * P1));
    return fmix64(s ^ ((uint64_t)n << 56));
}

// ---------------------------------------------------------------- unicode helpers
static inline bool is_sep_cp(uint32_t c) {
    if (c < 0x80) return !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'));
    if (c <= 0xBF) return true;
    if (c == 0xD7 || c == 0xF7) return true;
    if (c >= 0xD800 && c <= 0xDFFF) return true;
    if (c >= 0x2000 && c <= 0x206F) return true;
    if (c >= 0x2E00 && c <= 0x2E7F) return true;
    if (c >= 0x3000 && c <= 0x303F) return true;
    if (c >= 0xFE10 && c <= 0xFE1F) return true;
    if (c >= 0xFE30 && c <= 0xFE4F) return true;
    if (c == 0xFEFF || c == 0xFFFD) return true;
    if (c >= 0xFF01 && c <= 0xFF0F) return true;
    if (c >= 0xFF1A && c <= 0xFF20) return true;
    if (c >= 0xFF3B && c <= 0xFF40) return true;
    if (c >= 0xFF5B && c <= 0xFF65) return true;
    return false;
}
static inline uint32_t lower_cp(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    if (c < 0xC0) return c;
    if (c <= 0xDE && c != 0xD7) return c + 32;
    if (c >= 0x391 && c <= 0x3A9 && c != 0x3A2) return c + 32;
    if (c >= 0x410 && c <= 0x42F) return c + 32;
    if (c >= 0x400 && c <= 0x40F) return c + 80;
    return c;
}
static inline void put_utf8(std::string& s, uint32_t c) {
    if (c < 0x80) s.push_back((char)c);
    else if (c < 0x800) { s.push_back((char)(0xC0 | (c >> 6))); s.push_back((char)(0x80 | (c & 63))); }
    else if (c < 0x10000) { s.push_back((char)(0xE0 | (c >> 12))); s.push_back((char)(0x80 | ((c >> 6) & 63))); s.push_back((char)(0x80 | (c & 63))); }
    else { s.push_back((char)(0xF0 | (c >> 18))); s.push_back((char)(0x80 | ((c >> 12) & 63))); s.push_back((char)(0x80 | ((c >> 6) & 63))); s.push_back((char)(0x80 | (c & 63))); }
}
// strict UTF-8 decode of one code point; invalid -> U+FFFD consuming 1 byte
static inline uint32_t dec_utf8(const uint8_t* p, const uint8_t* e, int* len) {
    uint8_t b = p[0];
    if (b < 0x80) { *len = 1; return b; }
    int n; uint32_t c, mn;
    if ((b & 0xE0) == 0xC0) { n = 2; c = b & 0x1F; mn = 0x80; }
    else if ((b & 0xF0) == 0xE0) { n = 3; c = b & 0x0F; mn = 0x800; }
    else if ((b & 0xF8) == 0xF0) { n = 4; c = b & 0x07; mn = 0x10000; }
    else { *len = 1; return 0xFFFD; }
    if (p + n > e) { *len = 1; return 0xFFFD; }
    for (int i = 1; i < n; i++) { if ((p[i] & 0xC0) != 0x80) { *len = 1; return 0xFFFD; } c = (c << 6) | (p[i] & 63); }
    if (c < mn || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) { *len = 1; return 0xFFFD; }
    *len = n; return c;
}
static inline int hexv(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
// p points just after the opening quote. Decodes into out (UTF-8). Returns pointer after closing quote.
static const char* json_str(const char* p, const char* e, std::string& out) {
    out.clear();
    while (p < e && *p != '"') {
        if (*p != '\\') { const char* q = p; while (q < e && *q != '"' && *q != '\\') q++; out.append(p, q - p); p = q; continue; }
        p++; if (p >= e) break;
        char c = *p++;
        switch (c) {
            case 'n': out.push_back('\n'); break; case 't': out.push_back('\t'); break;
            case 'r': out.push_back('\r'); break; case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break; case '/': out.push_back('/'); break;
            case '\\': out.push_back('\\'); break; case '"': out.push_back('"'); break;
            case 'u': {
                if (p + 4 > e) { p = e; break; }
                uint32_t u = 0; for (int i = 0; i < 4; i++) u = (u << 4) | (uint32_t)hexv(p[i]); p += 4;
                if (u >= 0xD800 && u <= 0xDBFF && p + 6 <= e && p[0] == '\\' && p[1] == 'u') {
                    uint32_t l = 0; for (int i = 0; i < 4; i++) l = (l << 4) | (uint32_t)hexv(p[2 + i]);
                    if (l >= 0xDC00 && l <= 0xDFFF) { p += 6; u = 0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00); }
                    else u = 0xFFFD;
                } else if (u >= 0xD800 && u <= 0xDFFF) u = 0xFFFD;
                put_utf8(out, u); break;
            }
            default: out.push_back(c);
        }
    }
    return p < e ? p + 1 : e;
}

struct DocOut { uint32_t line; uint32_t nwords; std::string url; uint64_t texthash; };
struct ShardOut {
    std::vector<DocOut> docs;
    std::vector<uint32_t> mh;     // n x 1024
    std::vector<uint8_t> bits;    // n x 128
    uint64_t lt5 = 0, zero = 0, total_words = 0, empty_bins = 0, bad_json = 0;
    bool ok = false;
};

struct Worker {
    std::string text, url, word;
    std::vector<uint64_t> wh;
    uint64_t mins[K];
    uint8_t orig[K];
    void sign(ShardOut& so) {
        // tokenise
        wh.clear();
        const uint8_t* p = (const uint8_t*)text.data(); const uint8_t* e = p + text.size();
        word.clear();
        while (p < e) {
            int len; uint32_t c = dec_utf8(p, e, &len); p += len;
            if (is_sep_cp(c)) { if (!word.empty()) { wh.push_back(word_hash((const uint8_t*)word.data(), word.size())); word.clear(); } }
            else put_utf8(word, lower_cp(c));
        }
        if (!word.empty()) wh.push_back(word_hash((const uint8_t*)word.data(), word.size()));
        int n = (int)wh.size();
        for (int i = 0; i < K; i++) mins[i] = ~0ULL;
        auto add = [&](uint64_t h) { int b = (int)(h >> 54); uint64_t v = h & VMASK; if (v < mins[b]) mins[b] = v; };
        if (n >= 5) for (int i = 0; i + 5 <= n; i++) add(shingle_hash(&wh[i], 5));
        else { add(shingle_hash(wh.data(), n)); so.lt5++; if (n == 0) so.zero++; }
        // optimal densification (Shrivastava 2017)
        int nempty = 0;
        for (int i = 0; i < K; i++) { orig[i] = mins[i] != ~0ULL; nempty += !orig[i]; }
        so.empty_bins += nempty;
        if (nempty) for (int i = 0; i < K; i++) if (!orig[i]) {
            for (uint64_t t = 1;; t++) {
                int j = (int)(fmix64(0x5851f42d4c957f2dULL ^ g_seed ^ ((uint64_t)i << 32) ^ t) & (K - 1));
                if (orig[j]) { mins[i] = mins[j]; break; }
            }
        }
        size_t r = so.docs.size() - 1;
        uint32_t* m = &so.mh[r * K]; uint8_t* bt = &so.bits[r * (K / 8)];
        memset(bt, 0, K / 8);
        for (int i = 0; i < K; i++) { m[i] = (uint32_t)mins[i]; bt[i >> 3] |= (uint8_t)((mins[i] & 1) << (i & 7)); }
        so.docs.back().nwords = n; so.total_words += n;
    }
};

static void process_shard(const std::string& path, ShardOut& so) {
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) { fprintf(stderr, "cannot open %s\n", path.c_str()); return; }
    gzbuffer(gz, 1 << 20);
    Worker w;
    std::vector<char> buf; size_t have = 0; buf.resize(1 << 24);
    uint32_t lineno = 0; bool eof = false;
    so.docs.reserve(360000); so.mh.reserve((size_t)360000 * K); so.bits.reserve((size_t)360000 * K / 8);
    size_t start = 0;
    while (true) {
        // find newline in buf[start, have)
        char* nl = (char*)memchr(buf.data() + start, '\n', have - start);
        if (!nl) {
            if (eof) { if (start < have) nl = buf.data() + have; else break; }
            else {
                memmove(buf.data(), buf.data() + start, have - start); have -= start; start = 0;
                if (have == buf.size()) buf.resize(buf.size() * 2);
                int got = gzread(gz, buf.data() + have, (unsigned)(buf.size() - have));
                if (got <= 0) eof = true; else have += got;
                continue;
            }
        }
        const char* ls = buf.data() + start; const char* le = nl;
        // parse the object: keys "text", "timestamp", "url"
        w.text.clear(); w.url.clear(); bool got_text = false;
        const char* p = ls;
        std::string key;
        while (p < le) {
            while (p < le && *p != '"') p++;
            if (p >= le) break;
            p = json_str(p + 1, le, key);
            while (p < le && (*p == ' ' || *p == ':')) p++;
            if (p < le && *p == '"') {
                if (key == "text") { p = json_str(p + 1, le, w.text); got_text = true; }
                else if (key == "url") p = json_str(p + 1, le, w.url);
                else { std::string tmp; p = json_str(p + 1, le, tmp); }
            }
            while (p < le && (*p == ' ' || *p == ',')) p++;
        }
        if (!got_text) so.bad_json++;
        for (char& c : w.url) if (c == '\t' || c == '\n' || c == '\r') c = ' ';
        so.docs.push_back({lineno, 0, w.url, word_hash((const uint8_t*)w.text.data(), w.text.size())});
        so.mh.resize(so.docs.size() * K); so.bits.resize(so.docs.size() * (K / 8));
        w.sign(so);
        lineno++;
        start = (nl - buf.data()) + 1;
        if (start > have) start = have;
    }
    gzclose(gz);
    so.ok = true;
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s RAW_DIR OUT_DIR N THREADS NSHARDS [TAG]\n", argv[0]); return 1; }
    std::string raw = argv[1], out = argv[2];
    size_t N = strtoull(argv[3], 0, 10); int threads = atoi(argv[4]); int nshards = atoi(argv[5]);
    std::string tag = argc > 6 ? argv[6] : "10M";
    omp_set_num_threads(threads);
    if (getenv("MINHASH_SEED")) g_seed = fmix64(strtoull(getenv("MINHASH_SEED"), 0, 10) + 1) * (strtoull(getenv("MINHASH_SEED"), 0, 10) != 0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<ShardOut> so(nshards);
    std::vector<std::string> names(nshards);
    for (int s = 0; s < nshards; s++) { char b[64]; snprintf(b, 64, "c4-train.%05d-of-01024.json.gz", s); names[s] = b; }
#pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < nshards; s++) process_shard(raw + "/" + names[s], so[s]);
    double tsig = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t total = 0; for (auto& x : so) { if (!x.ok) { fprintf(stderr, "shard failed\n"); return 1; } total += x.docs.size(); }
    if (total < N) { fprintf(stderr, "only %zu docs available, need %zu\n", total, N); return 1; }
    fprintf(stderr, "signed %zu docs from %d shards in %.1f s\n", total, nshards, tsig);

    FILE* fb = fopen((out + "/sig1bit_" + tag + ".bin").c_str(), "wb");
    FILE* fm = fopen((out + "/minhash_" + tag + ".u32").c_str(), "wb");
    FILE* fi = fopen((out + "/doc_index_" + tag + ".tsv").c_str(), "wb");
    FILE* f1 = N >= 1000000 ? fopen((out + "/sig1bit_1M.bin").c_str(), "wb") : nullptr;
    if (!fb || !fm || !fi) { perror("open out"); return 1; }
    setvbuf(fi, nullptr, _IOFBF, 1 << 24);
    fprintf(fi, "row\tshard\tline\tn_words\turl\n");
    size_t row = 0; uint64_t lt5 = 0, zero = 0, words = 0, bad = 0; int last_shard = -1; size_t last_line = 0;
    std::vector<uint64_t> thash; thash.reserve(N);
    std::vector<uint32_t> nwords; nwords.reserve(N);
    for (int s = 0; s < nshards && row < N; s++) {
        size_t take = std::min(so[s].docs.size(), N - row);
        fwrite(so[s].bits.data(), K / 8, take, fb);
        fwrite(so[s].mh.data(), sizeof(uint32_t) * K, take, fm);
        if (f1 && row < 1000000) fwrite(so[s].bits.data(), K / 8, std::min(take, 1000000 - row), f1);
        for (size_t i = 0; i < take; i++) {
            auto& d = so[s].docs[i];
            fprintf(fi, "%zu\t%s\t%u\t%u\t%s\n", row + i, names[s].c_str(), d.line, d.nwords, d.url.c_str());
            words += d.nwords; if (d.nwords < 5) lt5++; if (d.nwords == 0) zero++;
            thash.push_back(d.texthash); nwords.push_back(d.nwords);
        }
        bad += so[s].bad_json;
        last_shard = s; last_line = take;
        row += take;
        std::vector<uint32_t>().swap(so[s].mh);   // free as we go
    }
    fclose(fb); fclose(fm); fclose(fi); if (f1) fclose(f1);
    double twrite = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - tsig;

    // exact-duplicate statistics: re-read the 1-bit and 32-bit signatures from disk
    auto dupstats = [&](const std::string& fn, size_t rowbytes, uint64_t& groups, uint64_t& redundant, uint64_t& in_groups, uint64_t& biggest) {
        FILE* f = fopen(fn.c_str(), "rb");
        std::vector<std::pair<uint64_t, uint32_t>> hs(N);
        std::vector<uint8_t> blk(rowbytes * 65536);
        for (size_t r0 = 0; r0 < N; r0 += 65536) {
            size_t n = std::min<size_t>(65536, N - r0);
            if (fread(blk.data(), rowbytes, n, f) != n) { fprintf(stderr, "short read\n"); exit(1); }
#pragma omp parallel for
            for (size_t i = 0; i < n; i++) hs[r0 + i] = {word_hash(&blk[i * rowbytes], rowbytes), (uint32_t)(r0 + i)};
        }
        fclose(f);
        __gnu_parallel::sort(hs.begin(), hs.end());
        groups = redundant = in_groups = biggest = 0;
        for (size_t i = 0; i < N;) {
            size_t j = i + 1; while (j < N && hs[j].first == hs[i].first) j++;
            if (j - i > 1) { groups++; redundant += j - i - 1; in_groups += j - i; biggest = std::max<uint64_t>(biggest, j - i); }
            i = j;
        }
    };
    uint64_t all_ebins = 0; for (auto& x : so) all_ebins += x.empty_bins;
    uint64_t g1, r1, i1, b1, g32, r32, i32, b32;
    dupstats(out + "/sig1bit_" + tag + ".bin", K / 8, g1, r1, i1, b1);
    dupstats(out + "/minhash_" + tag + ".u32", K * 4, g32, r32, i32, b32);
    std::vector<uint64_t> th = thash; __gnu_parallel::sort(th.begin(), th.end());
    uint64_t tdup = 0; for (size_t i = 1; i < th.size(); i++) tdup += th[i] == th[i - 1];
    std::vector<uint32_t> nw = nwords; std::sort(nw.begin(), nw.end());

    FILE* st = fopen((out + "/minhash_stats_" + tag + ".txt").c_str(), "w");
    for (FILE* o : {st, stderr}) {
        fprintf(o, "N=%zu\nshards_used=%d (last shard %s, lines 0..%zu)\n", N, last_shard + 1, names[last_shard].c_str(), last_line - 1);
        fprintf(o, "mean_words=%.2f median_words=%u p1_words=%u p99_words=%u max_words=%u\n", (double)words / N, nw[N / 2], nw[N / 100], nw[N * 99 / 100], nw[N - 1]);
        fprintf(o, "docs_lt5_words=%lu (one shingle of all words)\ndocs_0_words=%lu\nlines_without_text_field=%lu\n", lt5, zero, bad);
        fprintf(o, "mean_empty_bins_before_densification(all %zu signed docs)=%.1f of %d\n", total, (double)all_ebins / total, K);
        fprintf(o, "exact_dup_sig1bit: groups=%lu redundant_rows=%lu rows_in_groups=%lu largest_group=%lu\n", g1, r1, i1, b1);
        fprintf(o, "exact_dup_minhash32: groups=%lu redundant_rows=%lu rows_in_groups=%lu largest_group=%lu\n", g32, r32, i32, b32);
        fprintf(o, "exact_dup_raw_text(64-bit hash): redundant_rows=%lu\n", tdup);
        fprintf(o, "seconds_sign=%.1f seconds_write=%.1f threads=%d\n", tsig, twrite, threads);
    }
    fclose(st);
    return 0;
}
