// Empirically probe the smem operand layout of wgmma b1 (BGMMA) and D fragment layout.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "../kernels/wgmma_b1_gen.h"
#define N 64
__global__ void probe(const uint8_t* img, int nbytes, uint32_t offA, uint32_t offB,
                      uint32_t lboA, uint32_t sboA, uint32_t lboB, uint32_t sboB, int* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  for (int i = threadIdx.x; i < nbytes; i += blockDim.x) sm[i] = img[i];
  __syncthreads();
  uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  uint64_t dA = wgmma_desc(base + offA, lboA, sboA), dB = wgmma_desc(base + offB, lboB, sboB);
  int d[N/2]; for (int i = 0; i < N/2; i++) d[i] = 0;
  wgmma_fence();
  wgmma_b1_n64(d, dA, dB);
  wgmma_commit(); wgmma_wait0();
  for (int i = 0; i < N/2; i++) out[threadIdx.x * (N/2) + i] = d[i];
}
static uint8_t* dimg; static int* dout; static const int NB = 8192;
static std::vector<int> run(const std::vector<uint8_t>& img, uint32_t offA, uint32_t offB, uint32_t lA, uint32_t sA, uint32_t lB, uint32_t sB) {
  cudaMemcpy(dimg, img.data(), NB, cudaMemcpyHostToDevice);
  probe<<<1, 128, NB>>>(dimg, NB, offA, offB, lA, sA, lB, sB, dout);
  std::vector<int> o(128 * N/2); cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost);
  cudaError_t e = cudaGetLastError(); if (e) { printf("CUDA err %s\n", cudaGetErrorString(e)); exit(1);} return o;
}
int main(int argc, char** argv) {
  uint32_t lA = argc > 1 ? atoi(argv[1]) : 16, sA = argc > 2 ? atoi(argv[2]) : 256;
  uint32_t lB = argc > 3 ? atoi(argv[3]) : 16, sB = argc > 4 ? atoi(argv[4]) : 256;
  cudaMalloc(&dimg, NB); cudaMalloc(&dout, 128 * 32 * 4);
  const int ASZ = 4096, BOFF = 4096; // A region [0,4096), B region [4096,8192)
  // 1) which A bytes matter + which (thread,reg) = which row: A single byte 0xFF, B all ones
  printf("== A bytes: lbo=%u sbo=%u ; B lbo=%u sbo=%u\n", lA, sA, lB, sB);
  std::vector<uint8_t> img(NB);
  // thread/reg -> row/col map by: A all ones; B single byte
  int usedA = 0, usedB = 0;
  std::vector<int> Arow(ASZ, -1), Bcol(ASZ, -1);
  // D layout hypothesis: thread t: warp w=t/32, lane l=t%32; reg i: row = w*16 + l/4 + 8*((i%4)/2), col = 8*(i/4) + 2*(l%4) + (i%2)
  auto rowOf = [](int t, int i) { return (t / 32) * 16 + (t % 32) / 4 + 8 * ((i % 4) / 2); };
  auto colOf = [](int t, int i) { return 8 * (i / 4) + 2 * (t % 4) + (i % 2); };
  for (int p = 0; p < ASZ; p++) {
    std::fill(img.begin(), img.end(), 0); memset(&img[BOFF], 0xFF, 4096); img[p] = 0xFF;
    auto o = run(img, 0, BOFF, lA, sA, lB, sB);
    int rows[64] = {0}, tot = 0; bool consistent = true;
    for (int t = 0; t < 128; t++) for (int i = 0; i < 32; i++) if (o[t * 32 + i]) { rows[rowOf(t, i)]++; tot += o[t*32+i]; }
    int nr = 0, r0 = -1; for (int r = 0; r < 64; r++) if (rows[r]) { nr++; r0 = r; if (rows[r] != 64) consistent = false; }
    if (tot) { usedA++; if (nr == 1 && consistent && tot == 8 * 64) Arow[p] = r0; else Arow[p] = -2; }
  }
  for (int p = 0; p < ASZ; p++) {
    std::fill(img.begin(), img.end(), 0); memset(&img[0], 0xFF, 4096); img[BOFF + p] = 0xFF;
    auto o = run(img, 0, BOFF, lA, sA, lB, sB);
    int cols[64] = {0}, tot = 0; bool consistent = true;
    for (int t = 0; t < 128; t++) for (int i = 0; i < 32; i++) if (o[t * 32 + i]) { cols[colOf(t, i)]++; tot += o[t*32+i]; }
    int nc = 0, c0 = -1; for (int c = 0; c < 64; c++) if (cols[c]) { nc++; c0 = c; if (cols[c] != 64) consistent = false; }
    if (tot) { usedB++; if (nc == 1 && consistent && tot == 8 * 64) Bcol[p] = c0; else Bcol[p] = -2; }
  }
  printf("A bytes used: %d, B bytes used: %d\n", usedA, usedB);
  auto dump = [&](const char* nm, std::vector<int>& m) {
    printf("%s byte->index map (runs):\n", nm);
    int s = 0; for (int p = 1; p <= ASZ; p++) if (p == ASZ || m[p] != m[s]) { if (m[s] != -1) printf("  [%4d,%4d) -> %d\n", s, p, m[s]); s = p; }
  };
  dump("A(row)", Arow); dump("B(col)", Bcol);
  // 2) K position: for used bytes of A row 0 and B col 0, find matching (byteA,bitA) <-> (byteB,bitB)
  std::vector<int> a0, b0; for (int p = 0; p < ASZ; p++) { if (Arow[p] == 0) a0.push_back(p); if (Bcol[p] == 0) b0.push_back(p); }
  printf("row0 A bytes: %zu, col0 B bytes: %zu\n", a0.size(), b0.size());
  // match byte-level: A byte pa all ones row 0; B = single byte pb
  for (size_t x = 0; x < a0.size(); x++) {
    int match = -1, cnt = 0;
    for (size_t y = 0; y < b0.size(); y++) {
      std::fill(img.begin(), img.end(), 0); img[a0[x]] = 0xFF; img[BOFF + b0[y]] = 0xFF;
      auto o = run(img, 0, BOFF, lA, sA, lB, sB);
      int tot = 0; for (int v : o) tot += v; if (tot) { match = b0[y]; cnt += tot; }
    }
    printf("  A byte %d <-> B byte %d (popc %d)\n", a0[x], match, cnt);
  }
  // bit order within a byte: A bit j of byte a0[0] vs B bit j' of matching byte (assume b0[0])
  printf("bit match matrix (A bit row, B bit col) for first bytes:\n");
  for (int ja = 0; ja < 8; ja++) { for (int jb = 0; jb < 8; jb++) {
      std::fill(img.begin(), img.end(), 0); img[a0[0]] = 1 << ja; img[BOFF + b0[0]] = 1 << jb;
      auto o = run(img, 0, BOFF, lA, sA, lB, sB); int tot = 0; for (int v : o) tot += v; printf("%d", tot); } printf("\n"); }
  return 0;
}
