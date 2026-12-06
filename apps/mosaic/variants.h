// Gallery variant geometry, shared by the gallery builder (CPU) and the renderer (CUDA).
#pragma once
#include <cstdint>
#ifndef __CUDACC__
#define MV_FN inline
#else
#define MV_FN __host__ __device__ __forceinline__
#endif
#define MV_NUM_VARIANTS 210
struct MvVariant { int size, ox, oy, flip, gain256; };  // crop size (32/24/16), offset, h-flip, brightness gain * 256
MV_FN MvVariant mv_variant(int v) {
  MvVariant r; int g = v / 70; v %= 70;
  r.gain256 = g == 0 ? 256 : g == 1 ? 205 : 320;
  r.flip = v & 1; int u = v >> 1;
  if (u == 0) { r.size = 32; r.ox = 0; r.oy = 0; }
  else if (u < 10) { u -= 1; r.size = 24; r.ox = (u % 3) * 4; r.oy = (u / 3) * 4; }
  else { u -= 10; r.size = 16; r.ox = (u % 5) * 4; r.oy = (u / 5) * 4; }
  return r;
}
// fetch pixel channel of the variant view at integer crop coordinates (x, y) in [0, size)
MV_FN int mv_px(const uint8_t* base3072, const MvVariant& r, int x, int y, int c) {
  int sx = r.ox + (r.flip ? r.size - 1 - x : x), sy = r.oy + y;
  int val = (base3072[(sy * 32 + sx) * 3 + c] * r.gain256 + 128) >> 8;
  return val > 255 ? 255 : val;
}
MV_FN void mv_make_thumb(const uint8_t* base3072, int v, uint8_t* out192) {
  MvVariant r = mv_variant(v); int cell = r.size / 8;
  for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) for (int c = 0; c < 3; c++) {
    int s = 0; for (int dy = 0; dy < cell; dy++) for (int dx = 0; dx < cell; dx++) s += mv_px(base3072, r, x * cell + dx, y * cell + dy, c);
    out192[(y * 8 + x) * 3 + c] = (uint8_t)((s + cell * cell / 2) / (cell * cell));
  }
}
