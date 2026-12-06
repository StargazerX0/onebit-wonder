// Unit test: thermometer code makes Hamming distance exactly equal to the L1 distance of quantized pixels.
#include <cstdio>
#include <cstdlib>
#include "../apps/mosaic/thermo.h"
int main() {
  srand(7); long bad = 0, n = 200000;
  for (long t = 0; t < n; t++) {
    uint8_t a[192], b[192]; uint64_t ca[16], cb[16];
    int mode = t % 5;
    for (int i = 0; i < 192; i++) {
      a[i] = mode == 1 ? 0 : mode == 2 ? 255 : rand() & 255;
      b[i] = mode == 3 ? 255 - a[i] : mode == 4 ? (uint8_t)(a[i] + (rand() % 21) - 10) : rand() & 255;
    }
    th_encode(a, ca); th_encode(b, cb);
    int ham = 0, l1 = 0, pa = 0, la = 0;
    for (int w = 0; w < 16; w++) { ham += __builtin_popcountll(ca[w] ^ cb[w]); pa += __builtin_popcountll(ca[w]); }
    for (int i = 0; i < 192; i++) { l1 += abs(th_level(a[i]) - th_level(b[i])); la += th_level(a[i]); }
    bad += (ham != l1) || (pa != la) || (ca[15] != 0);  // also: popcount == sum of levels, padding bits 960..1023 are zero
  }
  printf("thermometer test: %ld cases, %ld failures -> %s\n", n, bad, bad ? "FAIL" : "PASS");
  return bad != 0;
}
