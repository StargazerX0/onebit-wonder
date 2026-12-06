// Thermometer code shared by CPU and CUDA code.
// Tile = 8x8 RGB = 192 values. Each value is quantized to 6 levels (0..5) and written as `level` ones followed by
// zeros in 5 bits -> 960 bits, zero-padded to 1024 (= 4 BGMMA k256 chunks). Value i owns bits [5i, 5i+5).
// Property (tests/test_thermo.cpp): Hamming(code(a), code(b)) == sum_i |level(a_i) - level(b_i)|  (exact L1 on levels).
#pragma once
#include <cstdint>
#ifndef __CUDACC__
#define TH_FN inline
#else
#define TH_FN __host__ __device__ __forceinline__
#endif
#define TH_VALUES 192
#define TH_BITS 5
#define TH_CODE_BYTES 128
TH_FN int th_level(int v) { return (v * TH_BITS + 127) / 255; }              // 0..255 -> 0..5, rounded
// code: 16 u64 words (little-endian bit order: bit k = word[k/64] >> (k%64))
TH_FN void th_encode(const uint8_t* rgb192, uint64_t* code16) {
  for (int w = 0; w < 16; w++) code16[w] = 0;
  for (int i = 0; i < TH_VALUES; i++) {
    uint64_t ones = (1ull << th_level(rgb192[i])) - 1;  // `level` ones
    int k = i * TH_BITS;
    code16[k >> 6] |= ones << (k & 63);
    if ((k & 63) > 64 - TH_BITS) code16[(k >> 6) + 1] |= ones >> (64 - (k & 63));
  }
}
