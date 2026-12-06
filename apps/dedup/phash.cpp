// 256-bit perceptual hash (pHash) of 32x32 RGB thumbnails.
// gray = 0.299R + 0.587G + 0.114B -> 2-D DCT-II of the 32x32 image -> low-frequency 16x16 block (256 coefficients)
// -> bit = coefficient > median of the 255 AC coefficients (the DC coefficient gets bit 0).
// Why pHash-256: 64-bit hashes collide too often at 1e7 images (birthday bound) and need K padded to 256 anyway;
// the 16x16 low-frequency block uses exactly one BGMMA k256 chunk and is insensitive to brightness/contrast changes and
// mild recompression; median thresholding makes every hash have popcount 127 or 128 (tight per-tile bounds for free).
// usage: phash base32.npy out.bin [N]      output: N x 32 bytes, bit k = coefficient (u = k/16, v = k%16), LSB-first
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
int main(int argc, char** argv) {
  if (argc < 3) { printf("usage: %s base32.npy out.bin [N]\n", argv[0]); return 1; }
  int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
  const uint8_t* m = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  size_t hdr = 10 + (m[8] | (m[9] << 8)); long N = (st.st_size - hdr) / 3072; if (argc > 3) N = std::min(N, atol(argv[3])); const uint8_t* base = m + hdr;
  float C[16][32]; for (int u = 0; u < 16; u++) for (int x = 0; x < 32; x++) C[u][x] = cosf((2 * x + 1) * u * M_PI / 64);
  std::vector<uint8_t> out((size_t)N * 32, 0);
#pragma omp parallel for schedule(static)
  for (long i = 0; i < N; i++) {
    const uint8_t* p = base + i * 3072; float g[32][32], t[16][32], d[256];
    for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) g[y][x] = 0.299f * p[(y * 32 + x) * 3] + 0.587f * p[(y * 32 + x) * 3 + 1] + 0.114f * p[(y * 32 + x) * 3 + 2];
    for (int u = 0; u < 16; u++) for (int x = 0; x < 32; x++) { float s = 0; for (int y = 0; y < 32; y++) s += C[u][y] * g[y][x]; t[u][x] = s; }
    for (int u = 0; u < 16; u++) for (int v = 0; v < 16; v++) { float s = 0; for (int x = 0; x < 32; x++) s += C[v][x] * t[u][x]; d[u * 16 + v] = s; }
    float srt[255]; for (int k = 1; k < 256; k++) srt[k - 1] = d[k]; std::nth_element(srt, srt + 127, srt + 255); float med = srt[127];
    for (int k = 1; k < 256; k++) if (d[k] > med) out[(size_t)i * 32 + k / 8] |= 1 << (k % 8);
  }
  FILE* f = fopen(argv[2], "wb"); fwrite(out.data(), 32, N, f); fclose(f); printf("wrote %ld hashes to %s\n", N, argv[2]); return 0;
}
