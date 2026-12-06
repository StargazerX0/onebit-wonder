// bitcore host-side helpers: BGMMA-order packing and CPU reference. Plain C++ (no CUDA needed).
// "Natural" format: vector v = kc*32 bytes (K rounded up to kc*256 bits, zero padded), bit k = (byte[k/8] >> (k%8)) & 1.
// BGMMA order (what wgmma b1 reads from shared memory with LBO=128, SBO=256, no swizzle):
//   library tile = 128 vectors: byte offset  q*4096 + (c/8)*256 + h*128 + (c%8)*16   (q = 256-bit chunk, h = 128-bit half)
//   query   tile =  64 vectors: byte offset  q*2048 + (r/8)*256 + h*128 + (r%8)*16
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
namespace bc {
const int LIB_TILE = 128, Q_TILE = 64;
inline int kc_of(int Kbits) { return (Kbits + 255) / 256; }
// src: n vectors, srcStride bytes each (>= ceil(K/8)); only the first srcBytes bytes of each are used.
inline void pack_tiles(const uint8_t* src, long n, size_t srcStride, size_t srcBytes, int kc, int tileVecs, std::vector<uint8_t>& dst) {
  long nT = (n + tileVecs - 1) / tileVecs; size_t tb = (size_t)kc * 32 * tileVecs, chunk = (size_t)32 * tileVecs;
  dst.assign((size_t)nT * tb, 0);
#pragma omp parallel for schedule(static)
  for (long v = 0; v < n; v++) {
    uint8_t tmp[32 * 64]; memset(tmp, 0, (size_t)kc * 32); memcpy(tmp, src + v * srcStride, std::min(srcBytes, (size_t)kc * 32));
    long T = v / tileVecs; int c = v % tileVecs;
    for (int q = 0; q < kc; q++) for (int h = 0; h < 2; h++)
      memcpy(&dst[T * tb + q * chunk + (c / 8) * 256 + h * 128 + (c % 8) * 16], tmp + q * 32 + h * 16, 16);
  }
}
inline int popcnt_bytes(const uint8_t* a, size_t nb) { int s = 0; for (size_t i = 0; i < nb; i++) s += __builtin_popcount(a[i]); return s; }
inline int and_popcnt(const uint8_t* a, const uint8_t* b, size_t nb) {
  int s = 0; size_t i = 0;
  for (; i + 8 <= nb; i += 8) { uint64_t x, y; memcpy(&x, a + i, 8); memcpy(&y, b + i, 8); s += __builtin_popcountll(x & y); }
  for (; i < nb; i++) s += __builtin_popcount(a[i] & b[i]);
  return s;
}
// largest LG (library tiles resident per CTA, multiple of W) that fits in H100 dynamic smem (227 KB)
inline int pick_LG(int kc, int W, int cap = 32) {
  long avail = 227 * 1024 - 64 - 2L * kc * 2048; int lg = (int)(avail / ((long)kc * 4096));
  lg = std::min(lg, cap); lg -= lg % W; return std::max(lg, W);
}
}  // namespace bc
