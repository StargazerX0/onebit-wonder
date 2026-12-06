// gen_synth: synthetic sparse 1024-bit fingerprints with planted near-duplicates, for trying `allpairs`
// without downloading PubChem. Output format = the real data: 128 bytes per row, bit k at byte k/8, bit k%8 (LSB first).
// Every third row (i % 3 == 1) is a copy of the previous row with 0..11 random bit flips, so the file always
// contains pairs above a Tanimoto 0.8 threshold; all other rows have 20..79 random bits set.
// usage: gen_synth out.bin N [seed]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s out.bin N [seed=12345]\n"
                    "  writes N synthetic 1024-bit fingerprints (128 bytes each) with planted near-duplicates\n", argv[0]);
    return 1;
  }
  char* end = nullptr;
  long N = strtol(argv[2], &end, 10);
  if (!end || *end || N <= 0) { fprintf(stderr, "N must be a positive integer, got '%s'\n", argv[2]); return 1; }
  uint64_t s = argc > 3 ? strtoull(argv[3], nullptr, 10) : 12345;
  if (s == 0) s = 12345;  // xorshift state must be non-zero
  FILE* f = fopen(argv[1], "wb");
  if (!f) { perror(argv[1]); return 1; }
  auto r = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  std::vector<uint8_t> prev(128, 0), cur(128);
  for (long i = 0; i < N; i++) {
    if (i % 3 == 1) {
      cur = prev; int flips = r() % 12;
      for (int k = 0; k < flips; k++) { int b = r() % 1024; cur[b / 8] ^= 1 << (b % 8); }
    } else {
      memset(cur.data(), 0, 128); int nbit = 20 + r() % 60;
      for (int k = 0; k < nbit; k++) { int b = r() % 1024; cur[b / 8] |= 1 << (b % 8); }
    }
    if (fwrite(cur.data(), 1, 128, f) != 128) { perror("write"); fclose(f); return 1; }
    prev = cur;
  }
  if (fclose(f)) { perror("close"); return 1; }
  fprintf(stderr, "wrote %ld fingerprints (%ld bytes) to %s\n", N, N * 128, argv[1]);
  return 0;
}
