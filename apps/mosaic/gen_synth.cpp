// gen_synth_mosaic: synthetic data for trying the mosaic and dedup apps without downloading anything.
//
// usage: gen_synth_mosaic <out_prefix> [n=200000] [dup=0.01] [seed=1] [w=640] [h=360] [frames=8]
//   writes <out_prefix>.npy          (n,32,32,3) uint8 images, same format as the real base32.npy gallery images
//          <out_prefix>_planted.txt  one line "src dup" per planted near-duplicate (row ids, src < dup)
//          <out_prefix>_clip.rgb     raw RGB24 video, `frames` frames of w x h (input for `mosaic`)
//   Images: smooth random images (random DCT coefficients with a 1/f amplitude fall-off up to frequency 15, per-image
//   mean colour), so their 8x8 thumbnails and 256-bit pHashes are spread out like those of photos. The last
//   round(dup*n) rows are planted near-duplicates of random earlier rows: 1/4 exact copies, the rest with a random
//   brightness gain (0.85..1.15), offset (-12..12) and Gaussian pixel noise (sigma 1..4).
//   Clip: a smooth moving colour field with a few moving discs.
//
// usage: gen_synth_mosaic check <planted.txt> <pairs.bin> <T>
//   pairs.bin = 12-byte records {uint32 i, uint32 j, int32 hamming} as written by `allpairs ... ham=T out=pairs.bin`.
//   Reports how many planted pairs are in the pair list with hamming <= T, and how many listed pairs are not explained
//   by the planted groups (two rows count as one group if they are copies of the same source row).
//
// Deterministic for a given seed (independent of the number of OpenMP threads). No dependencies.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_set>

static inline uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static inline double unif(uint64_t& s) { return (splitmix(s) >> 11) * (1.0 / 9007199254740992.0); }
static inline double gauss(uint64_t& s) {
  double u = unif(s), v = unif(s);
  return sqrt(-2.0 * log(u + 1e-300)) * cos(2 * M_PI * v);
}
static inline uint8_t clamp8(double x) { return x < 0 ? 0 : x > 255 ? 255 : (uint8_t)lrint(x); }

static bool write_npy_header(FILE* f, long n) {
  char dict[256];
  int len = snprintf(dict, sizeof dict, "{'descr': '|u1', 'fortran_order': False, 'shape': (%ld, 32, 32, 3), }", n);
  int total = 10 + len + 1;
  int pad = (64 - total % 64) % 64;
  std::string h(dict);
  h.append(pad, ' ');
  h.push_back('\n');
  unsigned short hl = (unsigned short)h.size();
  const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
  return fwrite(magic, 1, 8, f) == 8 && fputc(hl & 0xFF, f) != EOF && fputc(hl >> 8, f) != EOF &&
         fwrite(h.data(), 1, h.size(), f) == h.size();
}

// one smooth random 32x32 RGB image
static void make_image(uint64_t seed, const float (*C)[32], uint8_t* out) {
  uint64_t s = seed;
  float lum[16][16], chr[2][16][16];
  for (int u = 0; u < 16; u++)
    for (int v = 0; v < 16; v++) {
      float a = 45.f / (1.f + u + v);
      lum[u][v] = (u + v) ? a * (float)gauss(s) : 0.f;
      chr[0][u][v] = (u + v) ? 0.35f * a * (float)gauss(s) : 0.f;
      chr[1][u][v] = (u + v) ? 0.35f * a * (float)gauss(s) : 0.f;
    }
  float mean[3];
  for (int c = 0; c < 3; c++) mean[c] = 40.f + 175.f * (float)unif(s);
  for (int y = 0; y < 32; y++)
    for (int x = 0; x < 32; x++) {
      float L = 0, c0 = 0, c1 = 0;
      for (int u = 0; u < 16; u++)
        for (int v = 0; v < 16; v++) {
          float b = C[u][y] * C[v][x];
          L += lum[u][v] * b; c0 += chr[0][u][v] * b; c1 += chr[1][u][v] * b;
        }
      out[(y * 32 + x) * 3 + 0] = clamp8(mean[0] + L + c0);
      out[(y * 32 + x) * 3 + 1] = clamp8(mean[1] + L - 0.5 * (c0 + c1));
      out[(y * 32 + x) * 3 + 2] = clamp8(mean[2] + L + c1);
    }
}

static int check(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s check planted.txt pairs.bin T\n", argv[0]); return 1; }
  int T = atoi(argv[4]);
  FILE* f = fopen(argv[2], "r");
  if (!f) { perror(argv[2]); return 1; }
  std::vector<std::pair<uint32_t, uint32_t>> planted;
  std::vector<uint32_t> grp;  // grp[row] = source row of its planted group, or row itself
  unsigned long a, b;
  while (fscanf(f, "%lu %lu", &a, &b) == 2) {
    planted.emplace_back((uint32_t)a, (uint32_t)b);
    if (grp.size() <= b) grp.resize(b + 1, UINT32_MAX);
    grp[b] = (uint32_t)a;
  }
  fclose(f);
  auto root = [&](uint32_t r) { return (r < grp.size() && grp[r] != UINT32_MAX) ? grp[r] : r; };
  f = fopen(argv[3], "rb");
  if (!f) { perror(argv[3]); return 1; }
  std::unordered_set<uint64_t> found;
  struct Rec { uint32_t i, j; int32_t d; } r;
  long listed = 0, unexplained = 0;
  std::vector<long> hist(257, 0);
  while (fread(&r, sizeof r, 1, f) == 1) {
    if (r.d > T) continue;
    listed++;
    uint32_t i = r.i < r.j ? r.i : r.j, j = r.i < r.j ? r.j : r.i;
    found.insert((uint64_t)i << 32 | j);
    if (root(i) != root(j)) unexplained++;
  }
  fclose(f);
  long hit = 0;
  for (auto& p : planted) hit += found.count((uint64_t)p.first << 32 | p.second);
  printf("planted pairs: %zu, found with hamming <= %d: %ld (%.2f%%)\n", planted.size(), T, hit,
         planted.empty() ? 100.0 : 100.0 * hit / planted.size());
  printf("pairs listed with hamming <= %d: %ld, of which inside a planted group: %ld, not explained by the planted groups: %ld\n",
         T, listed, listed - unexplained, unexplained);
  return 0;
}

int main(int argc, char** argv) {
  if (argc >= 2 && !strcmp(argv[1], "check")) return check(argc, argv);
  if (argc < 2) {
    fprintf(stderr, "usage: %s out_prefix [n=200000] [dup=0.01] [seed=1] [w=640] [h=360] [frames=8]\n"
                    "       %s check planted.txt pairs.bin T\n", argv[0], argv[0]);
    return 1;
  }
  std::string pre = argv[1];
  long n = argc > 2 ? atol(argv[2]) : 200000;
  double dupf = argc > 3 ? atof(argv[3]) : 0.01;
  uint64_t seed = argc > 4 ? strtoull(argv[4], nullptr, 10) : 1;
  int W = argc > 5 ? atoi(argv[5]) : 640, H = argc > 6 ? atoi(argv[6]) : 360, F = argc > 7 ? atoi(argv[7]) : 8;
  if (n < 2 || dupf < 0 || dupf >= 1 || W < 8 || H < 8 || F < 1) { fprintf(stderr, "bad arguments\n"); return 1; }
  long nd = lround(dupf * n), no = n - nd;

  float C[16][32];
  for (int u = 0; u < 16; u++)
    for (int x = 0; x < 32; x++) C[u][x] = cosf((2 * x + 1) * u * (float)M_PI / 64);
  std::vector<uint8_t> img((size_t)n * 3072);
#pragma omp parallel for schedule(dynamic, 256)
  for (long i = 0; i < no; i++) make_image(seed * 0x100000001B3ull + (uint64_t)i * 0x9E3779B97F4A7C15ull, C, &img[(size_t)i * 3072]);
  std::vector<uint32_t> src(nd);
  { uint64_t s = seed ^ 0xD1B54A32D192ED03ull; for (long k = 0; k < nd; k++) src[k] = (uint32_t)(splitmix(s) % (uint64_t)no); }
#pragma omp parallel for schedule(static)
  for (long k = 0; k < nd; k++) {
    uint64_t s = (seed + 7) * 0xA0761D6478BD642Full + (uint64_t)k;
    const uint8_t* a = &img[(size_t)src[k] * 3072];
    uint8_t* d = &img[(size_t)(no + k) * 3072];
    if (k % 4 == 0) { memcpy(d, a, 3072); continue; }
    double gain = 0.85 + 0.3 * unif(s), off = -12 + 24 * unif(s), sig = 1 + 3 * unif(s);
    for (int p = 0; p < 3072; p++) d[p] = clamp8(a[p] * gain + off + sig * gauss(s));
  }
  FILE* f = fopen((pre + ".npy").c_str(), "wb");
  if (!f || !write_npy_header(f, n) || fwrite(img.data(), 3072, n, f) != (size_t)n) { perror((pre + ".npy").c_str()); return 1; }
  fclose(f);
  f = fopen((pre + "_planted.txt").c_str(), "w");
  if (!f) { perror((pre + "_planted.txt").c_str()); return 1; }
  for (long k = 0; k < nd; k++) fprintf(f, "%u %ld\n", src[k], no + k);
  fclose(f);

  // clip: moving colour field + moving discs
  f = fopen((pre + "_clip.rgb").c_str(), "wb");
  if (!f) { perror((pre + "_clip.rgb").c_str()); return 1; }
  std::vector<uint8_t> fr((size_t)W * H * 3);
  for (int t = 0; t < F; t++) {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        double u = (double)x / W, v = (double)y / H, ph = 0.15 * t;
        double r = 128 + 90 * sin(6.0 * u + ph) * cos(4.0 * v - 0.5 * ph);
        double g = 128 + 90 * sin(5.0 * v + 1.3 * ph + 2.0 * u);
        double b = 128 + 90 * cos(7.0 * (u + v) - ph);
        for (int k = 0; k < 3; k++) {
          double cx = 0.2 + 0.3 * k + 0.02 * t * (k + 1), cy = 0.3 + 0.2 * k + 0.01 * t, rad = 0.08 + 0.03 * k;
          double dx = (u - cx) * W / H, dy = v - cy;
          if (dx * dx + dy * dy < rad * rad) { r = k == 0 ? 240 : 30; g = k == 1 ? 230 : 40; b = k == 2 ? 250 : 50; }
        }
        uint8_t* p = &fr[((size_t)y * W + x) * 3];
        p[0] = clamp8(r); p[1] = clamp8(g); p[2] = clamp8(b);
      }
    if (fwrite(fr.data(), 1, fr.size(), f) != fr.size()) { perror("clip"); return 1; }
  }
  fclose(f);
  printf("wrote %s.npy (%ld x 32x32x3 uint8: %ld random + %ld planted near-duplicates), %s_planted.txt, "
         "%s_clip.rgb (%d frames of %dx%d RGB24)\n", pre.c_str(), n, no, nd, pre.c_str(), pre.c_str(), F, W, H);
  return 0;
}
