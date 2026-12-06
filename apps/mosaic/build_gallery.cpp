// Build an N-tile gallery (8x8 RGB thumbnails) from the base images (base32.npy: n x 32 x 32 x 3 uint8).
// Gallery item = (base image, variant). Variants, in priority order (lower index used first):
//   0..1    : whole image (32x32 -> 8x8 box filter), without / with horizontal flip
//   2..19   : 24x24 crops at offsets {0,4,8}^2 (3x3 box), without / with flip
//   20..69  : 16x16 crops at offsets {0,4,8,12,16}^2 (2x2 box), without / with flip
//   70..209 : the same 70 again with brightness gain 0.8, then 1.25   (only used if N > 70 x n_base)
// Output (sorted by thermometer-code popcount = sum of quantized levels, so that library tiles have near-constant |l|):
//   <out>.thumbs : N x 192 bytes (8x8x3 RGB)        <out>.meta : N x uint32 = variant << 24 | base index
// usage: build_gallery base32.npy N out_prefix
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "thermo.h"
#include "variants.h"
int main(int argc, char** argv) {
  if (argc < 4) { printf("usage: %s base32.npy N out_prefix\n", argv[0]); return 1; }
  long N = atol(argv[2]); std::string out = argv[3];
  int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
  const uint8_t* m = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  size_t hdr = 10 + (m[8] | (m[9] << 8)); long nb = (st.st_size - hdr) / 3072; const uint8_t* base = m + hdr;
  if (nb >= (1 << 24)) { printf("too many base images for 24-bit index\n"); return 1; }
  long V = (N + nb - 1) / nb; if (V > MV_NUM_VARIANTS) { printf("N too large: needs %ld variants (max %d)\n", V, MV_NUM_VARIANTS); return 1; }
  printf("base images: %ld, gallery: %ld, variants per image used: %ld\n", nb, N, V);
  std::vector<uint8_t> th((size_t)N * 192); std::vector<uint32_t> meta(N); std::vector<uint16_t> pop(N);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < N; i++) {
    int v = i / nb; long b = i % nb;
    mv_make_thumb(base + b * 3072, v, &th[(size_t)i * 192]);
    meta[i] = ((uint32_t)v << 24) | (uint32_t)b;
    int p = 0; for (int k = 0; k < 192; k++) p += th_level(th[(size_t)i * 192 + k]); pop[i] = p;
  }
  std::vector<long> start(962, 0); for (long i = 0; i < N; i++) start[pop[i] + 1]++;
  for (int p = 0; p < 961; p++) start[p + 1] += start[p];
  std::vector<uint32_t> perm(N); { std::vector<long> pos(start.begin(), start.end() - 1); for (long i = 0; i < N; i++) perm[pos[pop[i]]++] = i; }
  std::vector<uint8_t> th2((size_t)N * 192); std::vector<uint32_t> meta2(N);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < N; i++) { memcpy(&th2[(size_t)i * 192], &th[(size_t)perm[i] * 192], 192); meta2[i] = meta[perm[i]]; }
  FILE* f = fopen((out + ".thumbs").c_str(), "wb"); fwrite(th2.data(), 192, N, f); fclose(f);
  f = fopen((out + ".meta").c_str(), "wb"); fwrite(meta2.data(), 4, N, f); fclose(f);
  printf("wrote %s.thumbs / .meta\n", out.c_str());
  return 0;
}
