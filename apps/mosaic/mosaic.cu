// bitcore mosaic: every tile of every video frame is replaced by its exact nearest neighbour (L1 on quantized 8x8 RGB
// = Hamming on 1024-bit thermometer codes) in a gallery of up to 1e8 images, searched on the H100 1-bit tensor core.
// Offline renderer: raw RGB24 frames in, raw RGB24 frames + per-frame stats (JSON lines) out. HUD text is added by make_demo.py.
//
// usage: mosaic key=value ...
//   gallery=<prefix>  base=<base32.npy>  input=<raw rgb24>  w=1280 h=720  frames=F0:F1  grid=100x56
//   out=<raw rgb24, appended>  stats=<jsonl, appended>  ow=1600 oh=896  idx=<uint32 tile indices per frame, appended>
//   mode=tensor|popc|split|zoom   fps=24 (video clock for the real-time simulation)   smooth=<tau, -1 = off>
//   zoom=cx,cy,factor (mode=zoom: freeze frame F0, animate the view over F1-F0 output frames)
//   gpus=0,1,..  (mode=tensor|zoom: the gallery is split across the GPUs, each scans its slice, top-1 keys are merged on the host)
//   dedup=tau,radius  OPTIONAL, not exact top-1: a tile whose best image (same source photo) also appears within `radius` tiles
//                     may take another image whose distance is within tau of its optimum (second, thresholded pass over a
//                     pseudo-random 1/sub of the gallery; dedup=tau,radius,sub; default sub=16).
// Real-time simulation: each engine starts a new search when it is idle and its result becomes visible only after the
// *measured* GPU time (upload + encode + search + smoothing + render) has elapsed on the video clock.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <map>
#include <vector>
#include <chrono>
#include <thread>
#include <functional>
#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>
#include "../../kernels/popc_baseline.cuh"
#include "thermo.h"
#include "variants.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

__global__ void k_encode_gallery(const uint8_t* th, long i0, long n, uint8_t* lib, uint16_t* pop) {
  long j = (long)blockIdx.x * blockDim.x + threadIdx.x; if (j >= n) return; long i = i0 + j;
  uint8_t px[192]; for (int k = 0; k < 192; k++) px[k] = th[j * 192 + k];
  uint64_t code[16]; th_encode(px, code);
  int p = 0; for (int w = 0; w < 16; w++) p += __popcll(code[w]); pop[i] = (uint16_t)p;
  uint8_t* dst = lib + (i >> 7) * 16384 + ((i & 127) >> 3) * 256 + (i & 7) * 16;
  for (int pc = 0; pc < 8; pc++) { uint64_t* d = (uint64_t*)(dst + (pc >> 1) * 4096 + (pc & 1) * 128); d[0] = code[2 * pc]; d[1] = code[2 * pc + 1]; }
}
__global__ void k_encode_frame(const uint8_t* frame, int W, int H, int cols, int rows, uint8_t* qt, uint64_t* qnat, int* qpop,
                               unsigned long long* best, unsigned long long* pbest) {
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= cols * rows) return; int tx = t % cols, ty = t / cols;
  uint8_t px[192];
  for (int cy = 0; cy < 8; cy++) for (int cx = 0; cx < 8; cx++) {
    float x0 = (tx + cx / 8.f) * W / cols, x1 = (tx + (cx + 1) / 8.f) * W / cols, y0 = (ty + cy / 8.f) * H / rows, y1 = (ty + (cy + 1) / 8.f) * H / rows;
    int ix0 = (int)x0, ix1 = min(W, max(ix0 + 1, (int)ceilf(x1))), iy0 = (int)y0, iy1 = min(H, max(iy0 + 1, (int)ceilf(y1)));
    int s[3] = {0, 0, 0}, cnt = (ix1 - ix0) * (iy1 - iy0);
    for (int y = iy0; y < iy1; y++) for (int x = ix0; x < ix1; x++) for (int c = 0; c < 3; c++) s[c] += frame[(y * W + x) * 3 + c];
    for (int c = 0; c < 3; c++) px[(cy * 8 + cx) * 3 + c] = (uint8_t)((s[c] + cnt / 2) / cnt);
  }
  uint64_t code[16]; th_encode(px, code);
  int p = 0; for (int w = 0; w < 16; w++) { p += __popcll(code[w]); qnat[t * 16 + w] = code[w]; } qpop[t] = p;
  uint8_t* dst = qt + (size_t)(t >> 6) * 8192 + ((t & 63) >> 3) * 256 + (t & 7) * 16;
  for (int pc = 0; pc < 8; pc++) { uint64_t* d = (uint64_t*)(dst + (pc >> 1) * 2048 + (pc & 1) * 128); d[0] = code[2 * pc]; d[1] = code[2 * pc + 1]; }
  best[t] = 0; pbest[t] = ~0ull;
}
__global__ void k_decode(const unsigned long long* best, const unsigned long long* pbest, const int* qpop, int tensor, uint32_t* idx, int* ham, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
  if (tensor) { idx[t] = 0xFFFFFFFFu - (uint32_t)best[t]; ham[t] = qpop[t] - ((int)(best[t] >> 32) - BC_KEY_BIAS); }
  else { idx[t] = (uint32_t)pbest[t]; ham[t] = (int)(pbest[t] >> 32); }
}
// temporal smoothing: keep the previous frame's image for a tile if it is within tau of the new optimum
__global__ void k_smooth(uint32_t* idx, int* ham, const uint32_t* prev, const uint64_t* qnat, const uint8_t* lib, int tau, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return; uint32_t i = prev[t]; if (i == 0xFFFFFFFFu) return;
  const uint8_t* src = lib + (size_t)(i >> 7) * 16384 + ((i & 127) >> 3) * 256 + (i & 7) * 16; int d = 0;
  for (int pc = 0; pc < 8; pc++) { const uint64_t* s = (const uint64_t*)(src + (pc >> 1) * 4096 + (pc & 1) * 128); d += __popcll(s[0] ^ qnat[t * 16 + 2 * pc]) + __popcll(s[1] ^ qnat[t * 16 + 2 * pc + 1]); }
  if (d <= ham[t] + tau) { idx[t] = i; ham[t] = d; }
}
// render a view (in tile units) of the mosaic into a destination rectangle; tiles are drawn from the 32x32 base image
// of the matched gallery item (same crop / flip / gain as the 8x8 thumbnail that was matched).
__global__ void k_render(uint8_t* out, int OW, int OH, int dx, int dy, int dw, int dh, float vx, float vy, float vw, float vh,
                         const uint32_t* idx, int cols, int rows, const uint32_t* meta, const uint8_t* base) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; if (x >= dw || y >= dh) return;
  float u = vx + (x + 0.5f) / dw * vw, v = vy + (y + 0.5f) / dh * vh;
  uint8_t* o = out + ((size_t)(dy + y) * OW + dx + x) * 3;
  if (u < 0 || v < 0 || u >= cols || v >= rows) { o[0] = o[1] = o[2] = 16; return; }
  int tx = (int)u, ty = (int)v; uint32_t id = idx[ty * cols + tx]; if (id == 0xFFFFFFFFu) { o[0] = o[1] = o[2] = 16; return; }
  uint32_t m = meta[id]; MvVariant r = mv_variant(m >> 24); const uint8_t* b = base + (size_t)(m & 0xFFFFFF) * 3072;
  float foot = r.size * vw / dw;  // source pixels per output pixel
  int ss = foot <= 1.f ? 1 : foot >= 4.f ? 4 : (int)ceilf(foot);
  float acc[3] = {0, 0, 0};
  for (int sy = 0; sy < ss; sy++) for (int sx = 0; sx < ss; sx++) {
    float fu = (u - tx) * r.size + (sx + 0.5f) / ss * foot - foot * 0.5f - 0.5f, fv = (v - ty) * r.size + (sy + 0.5f) / ss * foot - foot * 0.5f - 0.5f;
    fu = fminf(fmaxf(fu, 0.f), r.size - 1.f); fv = fminf(fmaxf(fv, 0.f), r.size - 1.f);
    int x0 = (int)fu, y0 = (int)fv, x1 = min(x0 + 1, r.size - 1), y1 = min(y0 + 1, r.size - 1); float ax = fu - x0, ay = fv - y0;
    for (int c = 0; c < 3; c++)
      acc[c] += (1 - ay) * ((1 - ax) * mv_px(b, r, x0, y0, c) + ax * mv_px(b, r, x1, y0, c)) + ay * ((1 - ax) * mv_px(b, r, x0, y1, c) + ax * mv_px(b, r, x1, y1, c));
  }
  for (int c = 0; c < 3; c++) o[c] = (uint8_t)(acc[c] / (ss * ss) + 0.5f);
}

static std::map<std::string, std::string> A;
static std::string arg(const char* k, const char* def) { return A.count(k) ? A[k] : def; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Side { uint32_t *idx, *prev, *shown; int* ham; double busyUntil = -1, ms = 0; bool pending = false, hasShown = false; long runs = 0; double msSum = 0; };
struct Dev {  // one GPU holding a contiguous slice of the gallery
  int dev; long idx0, n; int nLT;
  uint8_t *d_lib, *d_frame, *d_qt; uint16_t* d_pop; int *d_bmin, *d_qpop, *d_ra; uint64_t* d_qnat; unsigned long long *d_best, *d_pbest, *d_cnt; BcHit* d_hits;
  BcParams bp; std::vector<unsigned long long> best; std::vector<BcHit> hits; unsigned long long nhits;
};
static const size_t HITCAP = 8u << 20;

int main(int argc, char** argv) {
  for (int i = 1; i < argc; i++) { std::string s = argv[i]; size_t e = s.find('='); if (e != std::string::npos) A[s.substr(0, e)] = s.substr(e + 1); }
  std::string gal = arg("gallery", ""), mode = arg("mode", "tensor");
  int W = atoi(arg("w", "1280").c_str()), H = atoi(arg("h", "720").c_str()), OW = atoi(arg("ow", "1600").c_str()), OH = atoi(arg("oh", "896").c_str());
  int cols, rows; sscanf(arg("grid", "100x56").c_str(), "%dx%d", &cols, &rows); int F0, F1; sscanf(arg("frames", "0:48").c_str(), "%d:%d", &F0, &F1);
  double vfps = atof(arg("fps", "24").c_str()); int tau = atoi(arg("smooth", "-1").c_str());
  int ddTau = -1, ddR = 2, ddSub = 16; if (A.count("dedup")) sscanf(A["dedup"].c_str(), "%d,%d,%d", &ddTau, &ddR, &ddSub);
  std::vector<int> gpus; { std::string g = arg("gpus", "0"); size_t p = 0; while (p < g.size()) { size_t e = g.find(',', p); if (e == std::string::npos) e = g.size(); gpus.push_back(atoi(g.substr(p, e - p).c_str())); p = e + 1; } }
  const int G = gpus.size(); const int nT = cols * rows, nQT = (nT + 63) / 64;
  if (G > 1 && (mode == "split" || mode == "popc" || mode == "check" || tau >= 0)) { fprintf(stderr, "split/popc/check/smooth need a single GPU\n"); return 1; }
  // ---- gallery, sliced over the GPUs
  struct stat st; if (stat((gal + ".meta").c_str(), &st)) { fprintf(stderr, "no gallery %s\n", gal.c_str()); return 1; }
  long N = st.st_size / 4; int nLTall = (int)((N + 127) / 128);
  std::vector<Dev> D(G); std::vector<uint16_t> hpop(N);
  double tl = now();
  { std::vector<std::thread> th;
    for (int g = 0; g < G; g++) th.emplace_back([&, g]() {
      Dev& d = D[g]; d.dev = gpus[g]; CK(cudaSetDevice(d.dev));
      int tA = (int)((long)nLTall * g / G), tB = (int)((long)nLTall * (g + 1) / G); d.nLT = tB - tA; d.idx0 = (long)tA * 128; d.n = std::min((long)tB * 128, N) - d.idx0;
      CK(cudaMalloc(&d.d_lib, (size_t)d.nLT * 16384)); CK(cudaMemset(d.d_lib, 0, (size_t)d.nLT * 16384));
      CK(cudaMalloc(&d.d_pop, (size_t)d.nLT * 128 * 2)); CK(cudaMemset(d.d_pop, 0xFF, (size_t)d.nLT * 128 * 2));
      int fd = open((gal + ".thumbs").c_str(), O_RDONLY); const long CH = 2 << 20; std::vector<uint8_t> buf((size_t)CH * 192); uint8_t* d_th; CK(cudaMalloc(&d_th, (size_t)CH * 192));
      for (long i0 = 0; i0 < d.n; i0 += CH) { long n = std::min(CH, d.n - i0); size_t got = 0, want = (size_t)n * 192;
        while (got < want) { ssize_t r = pread(fd, buf.data() + got, want - got, (off_t)(d.idx0 + i0) * 192 + got); if (r <= 0) { fprintf(stderr, "read error\n"); exit(1); } got += r; }
        CK(cudaMemcpy(d_th, buf.data(), want, cudaMemcpyHostToDevice)); k_encode_gallery<<<(unsigned)((n + 255) / 256), 256>>>(d_th, i0, n, d.d_lib, d.d_pop); CK(cudaDeviceSynchronize()); }
      close(fd); cudaFree(d_th);
      std::vector<uint16_t> pop((size_t)d.nLT * 128); CK(cudaMemcpy(pop.data(), d.d_pop, pop.size() * 2, cudaMemcpyDeviceToHost)); std::vector<int> bmin(d.nLT, 1 << 20);
      for (long i = 0; i < d.n; i++) { bmin[i >> 7] = std::min(bmin[i >> 7], (int)pop[i]); hpop[d.idx0 + i] = pop[i]; }
      CK(cudaMalloc(&d.d_bmin, d.nLT * 4)); CK(cudaMemcpy(d.d_bmin, bmin.data(), d.nLT * 4, cudaMemcpyHostToDevice));
      CK(cudaMalloc(&d.d_frame, (size_t)W * H * 3)); CK(cudaMalloc(&d.d_qt, (size_t)nQT * 8192)); CK(cudaMemset(d.d_qt, 0, (size_t)nQT * 8192));
      CK(cudaMalloc(&d.d_qnat, (size_t)nT * 128)); CK(cudaMalloc(&d.d_qpop, nT * 4)); CK(cudaMalloc(&d.d_best, nT * 8)); CK(cudaMalloc(&d.d_pbest, nT * 8));
      CK(cudaMalloc(&d.d_ra, nQT * 64 * 4)); CK(cudaMalloc(&d.d_cnt, 8)); CK(cudaMalloc(&d.d_hits, HITCAP * sizeof(BcHit)));
      d.best.resize(nT); d.hits.resize(ddTau >= 0 ? HITCAP : 1);
      BcParams bp{}; bp.lib = d.d_lib; bp.qry = d.d_qt; bp.libPop = d.d_pop; bp.tileBmin = d.d_bmin; bp.best = d.d_best; bp.nLib = d.n; bp.nQ = nT; bp.nLibTiles = d.nLT; bp.nQTiles = nQT; bp.kc = 4; bp.LG = 2;
      bp.libIdx0 = d.idx0; bp.qRa = d.d_ra; bp.out = d.d_hits; bp.outCount = d.d_cnt; bp.outCap = HITCAP; bp.alpha = 2; bp.beta = 1; d.bp = bp;
    });
    for (auto& t : th) t.join(); }
  CK(cudaSetDevice(gpus[0]));
  uint8_t *d_lib = D[0].d_lib, *d_frame = D[0].d_frame, *d_qt = D[0].d_qt, *d_out, *d_base; uint16_t* d_pop = D[0].d_pop; uint64_t* d_qnat = D[0].d_qnat; int* d_qpop = D[0].d_qpop;
  unsigned long long *d_best = D[0].d_best, *d_pbest = D[0].d_pbest; uint32_t* d_meta; std::vector<uint32_t> meta(N);
  { FILE* f = fopen((gal + ".meta").c_str(), "rb"); if (fread(meta.data(), 4, N, f) != (size_t)N) return 1; fclose(f);
    CK(cudaMalloc(&d_meta, N * 4)); CK(cudaMemcpy(d_meta, meta.data(), N * 4, cudaMemcpyHostToDevice)); }
  { int fd = open(arg("base", "").c_str(), O_RDONLY); if (fd < 0 || fstat(fd, &st)) { fprintf(stderr, "no base file\n"); return 1; }
    const uint8_t* m = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); size_t hdr = 10 + (m[8] | (m[9] << 8));
    CK(cudaMalloc(&d_base, st.st_size - hdr)); CK(cudaMemcpy(d_base, m + hdr, st.st_size - hdr, cudaMemcpyHostToDevice)); munmap((void*)m, st.st_size); close(fd); }
  fprintf(stderr, "gallery %ld items loaded+encoded on %d GPU(s) in %.1f s\n", N, G, now() - tl);
  CK(cudaMalloc(&d_out, (size_t)OW * OH * 3));
  Side S[2];
  for (auto& s : S) { CK(cudaMalloc(&s.idx, nT * 4)); CK(cudaMalloc(&s.prev, nT * 4)); CK(cudaMalloc(&s.shown, nT * 4)); CK(cudaMalloc(&s.ham, nT * 4));
    CK(cudaMemset(s.prev, 0xFF, nT * 4)); CK(cudaMemset(s.shown, 0xFF, nT * 4)); }
  PbParams pp{}; pp.lib = d_lib; pp.qnat = d_qnat; pp.libPop = d_pop; pp.best = d_pbest; pp.nLib = N; pp.nQ = nT; pp.nLibTiles = nLTall; pp.LT = 2;
  int fdin = open(arg("input", "").c_str(), O_RDONLY); if (fdin < 0) { fprintf(stderr, "no input\n"); return 1; }
  std::vector<uint8_t> frame((size_t)W * H * 3), outb((size_t)OW * OH * 3);
  auto readFrame = [&](int f) { if (pread(fdin, frame.data(), frame.size(), (off_t)f * frame.size()) != (ssize_t)frame.size()) { fprintf(stderr, "frame %d read failed\n", f); exit(1); } };
  std::vector<uint32_t> hidx(nT); std::vector<int> hham(nT), hqpop(nT), hra(nQT * 64); unsigned long long lastHits = 0; long lastChanged = 0;
  auto forDevs = [&](const std::function<void(Dev&)>& fn) {
    if (G == 1) { fn(D[0]); return; }
    std::vector<std::thread> th; for (int g = 0; g < G; g++) th.emplace_back([&, g]() { CK(cudaSetDevice(D[g].dev)); fn(D[g]); }); for (auto& t : th) t.join(); CK(cudaSetDevice(gpus[0]));
  };
  // one full search for side s on the frame currently in `frame`; returns measured wall ms (frame upload -> final indices on GPU 0)
  auto search = [&](int s, bool tensor) {
    CK(cudaDeviceSynchronize()); double t0 = now();
    if (!tensor) {
      CK(cudaMemcpy(d_frame, frame.data(), frame.size(), cudaMemcpyHostToDevice));
      k_encode_frame<<<(nT + 127) / 128, 128>>>(d_frame, W, H, cols, rows, d_qt, d_qnat, d_qpop, d_best, d_pbest);
      CK((pb_launch<4, BC_TOP1>(pp)));
      k_decode<<<(nT + 255) / 256, 256>>>(d_best, d_pbest, d_qpop, 0, S[s].idx, S[s].ham, nT);
    } else {
      forDevs([&](Dev& d) {
        CK(cudaMemcpy(d.d_frame, frame.data(), frame.size(), cudaMemcpyHostToDevice));
        k_encode_frame<<<(nT + 127) / 128, 128>>>(d.d_frame, W, H, cols, rows, d.d_qt, d.d_qnat, d.d_qpop, d.d_best, d.d_pbest);
        CK(bc_launch<BC_TOP1>(d.bp, 1)); CK(cudaMemcpy(d.best.data(), d.d_best, nT * 8, cudaMemcpyDeviceToHost));
      });
      CK(cudaMemcpy(hqpop.data(), d_qpop, nT * 4, cudaMemcpyDeviceToHost));
      for (int t = 0; t < nT; t++) { unsigned long long b = 0; for (auto& d : D) b = std::max(b, d.best[t]); hidx[t] = 0xFFFFFFFFu - (uint32_t)b; hham[t] = hqpop[t] - ((int)(b >> 32) - BC_KEY_BIAS); }
      if (ddTau >= 0) {  // OPTIONAL neighbourhood de-duplication (not exact top-1)
        auto src = [&](uint32_t id) { return meta[id] & 0xFFFFFF; };
        std::fill(hra.begin(), hra.end(), 1 << 30); int nconf = 0;
        for (int t = 0; t < nT; t++) { int x = t % cols, y = t / cols; bool conf = false;
          for (int dy = -ddR; dy <= ddR && !conf; dy++) for (int dx = -ddR; dx <= ddR; dx++) { int xx = x + dx, yy = y + dy; if ((dx || dy) && xx >= 0 && yy >= 0 && xx < cols && yy < rows && src(hidx[yy * cols + xx]) == src(hidx[t])) { conf = true; break; } }
          if (conf) { hra[t] = hqpop[t] - (hham[t] + ddTau); nconf++; } }
        forDevs([&](Dev& d) { CK(cudaMemcpy(d.d_ra, hra.data(), hra.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(d.d_cnt, 0, 8)); { BcParams q = d.bp; q.subsample = ddSub; CK(bc_launch<BC_THRESH>(q, 1)); }
          CK(cudaMemcpy(&d.nhits, d.d_cnt, 8, cudaMemcpyDeviceToHost)); size_t got = std::min<size_t>(d.nhits, HITCAP); if (got) CK(cudaMemcpy(d.hits.data(), d.d_hits, got * sizeof(BcHit), cudaMemcpyDeviceToHost)); });
        std::vector<std::vector<std::pair<int, uint32_t>>> cand(nT); lastHits = 0;
        for (auto& d : D) { size_t got = std::min<size_t>(d.nhits, HITCAP); lastHits += d.nhits; for (size_t i = 0; i < got; i++) { const BcHit& h = d.hits[i]; cand[h.q].emplace_back(hqpop[h.q] + hpop[h.l] - 2 * h.c, h.l); } }
        lastChanged = 0;
        for (int t = 0; t < nT; t++) { if (cand[t].empty()) continue; std::sort(cand[t].begin(), cand[t].end()); int x = t % cols, y = t / cols;
          for (auto& c : cand[t]) { bool clash = false;   // neighbours already fixed: all tiles before t in raster order, plus not-yet-visited ones keep their top-1 for now
            for (int dy = -ddR; dy <= ddR && !clash; dy++) for (int dx = -ddR; dx <= ddR; dx++) { int xx = x + dx, yy = y + dy; if ((dx || dy) && xx >= 0 && yy >= 0 && xx < cols && yy < rows && src(hidx[yy * cols + xx]) == src(c.second)) { clash = true; break; } }
            if (!clash) { if (c.second != hidx[t]) lastChanged++; hidx[t] = c.second; hham[t] = c.first; break; } } }
      }
      CK(cudaMemcpy(S[s].idx, hidx.data(), nT * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(S[s].ham, hham.data(), nT * 4, cudaMemcpyHostToDevice));
    }
    if (tau >= 0) k_smooth<<<(nT + 255) / 256, 256>>>(S[s].idx, S[s].ham, S[s].prev, d_qnat, d_lib, tau, nT);
    CK(cudaMemcpy(S[s].prev, S[s].idx, nT * 4, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize()); return (now() - t0) * 1e3;
  };
  auto render = [&](int s, int dx, int dy, int dw, int dh, float vx, float vy, float vw, float vh) {
    dim3 b(16, 16), g((dw + 15) / 16, (dh + 15) / 16);
    k_render<<<g, b>>>(d_out, OW, OH, dx, dy, dw, dh, vx, vy, vw, vh, S[s].shown, cols, rows, d_meta, d_base);
  };
  readFrame(F0); search(0, true); search(0, true); CK(cudaMemset(S[0].prev, 0xFF, nT * 4));  // warm-up (not measured)
  if (mode == "check") {
    CK(cudaMemset(S[0].prev, 0xFF, nT * 4));  // correctness: tensor-core result == CUDA-core result == CPU brute force (on `ncpu` tiles per frame), exact index + distance
    int ncpu = atoi(arg("ncpu", "64").c_str()); long badGpu = 0, badCpu = 0, nf = 0;
    int fdT = open((gal + ".thumbs").c_str(), O_RDONLY); const uint8_t* th = (const uint8_t*)mmap(nullptr, (size_t)N * 192, PROT_READ, MAP_SHARED, fdT, 0);
    std::vector<uint32_t> i0(nT), i1(nT); std::vector<int> h0(nT), h1(nT); std::vector<uint64_t> qn((size_t)nT * 16);
    for (int f = F0; f < F1; f++, nf++) {
      readFrame(f); search(0, true); search(1, false);
      CK(cudaMemcpy(i0.data(), S[0].idx, nT * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(i1.data(), S[1].idx, nT * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h0.data(), S[0].ham, nT * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), S[1].ham, nT * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(qn.data(), d_qnat, qn.size() * 8, cudaMemcpyDeviceToHost));
      for (int t = 0; t < nT; t++) badGpu += (i0[t] != i1[t] || h0[t] != h1[t]);
      std::vector<int> tl(ncpu); for (int k = 0; k < ncpu; k++) tl[k] = (int)(((long)k * 7919 + f * 131) % nT);
      std::vector<unsigned long long> bestc(ncpu, ~0ull);
#pragma omp parallel
      { std::vector<unsigned long long> loc(ncpu, ~0ull);
#pragma omp for schedule(static) nowait
        for (long l = 0; l < N; l++) { uint64_t code[16]; th_encode(th + (size_t)l * 192, code);
          for (int k = 0; k < ncpu; k++) { const uint64_t* q = &qn[(size_t)tl[k] * 16]; int d = 0; for (int w = 0; w < 16; w++) d += __builtin_popcountll(q[w] ^ code[w]);
            unsigned long long key = ((unsigned long long)d << 32) | (uint32_t)l; if (key < loc[k]) loc[k] = key; } }
#pragma omp critical
        for (int k = 0; k < ncpu; k++) bestc[k] = std::min(bestc[k], loc[k]); }
      for (int k = 0; k < ncpu; k++) badCpu += ((uint32_t)bestc[k] != i0[tl[k]] || (int)(bestc[k] >> 32) != h0[tl[k]]);
    }
    printf("CHECK N=%ld tiles=%d frames=%ld: tensor-core vs CUDA-core top-1 mismatches: %ld of %ld; tensor-core vs CPU brute force (from thumbnails, L1 via thermometer code): %ld of %ld -> %s\n",
           N, nT, nf, badGpu, nf * nT, badCpu, nf * ncpu, (badGpu || badCpu) ? "FAIL" : "PASS");
    return (badGpu || badCpu) ? 1 : 0;
  }
  FILE* fout = fopen(arg("out", "out.rgb").c_str(), "ab"); FILE* fst = fopen(arg("stats", "stats.jsonl").c_str(), "a");
  FILE* fidx = A.count("idx") ? fopen(A["idx"].c_str(), "ab") : nullptr; std::vector<uint32_t> hshown(nT);  // idx=<file>: per output frame, the gallery index shown in every tile (uint32 x tiles, per side; 0xFFFFFFFF = nothing shown yet)
  const bool split = mode == "split", zoom = mode == "zoom"; const bool side0tensor = mode != "popc";
  float zcx = cols / 2.f, zcy = rows / 2.f, zf = 8; if (zoom) sscanf(arg("zoom", "50,28,8").c_str(), "%f,%f,%f", &zcx, &zcy, &zf);
  for (int f = F0; f < F1; f++) {
    double t = (f - F0) / vfps; double renderMs = 0;
    if (!zoom || f == F0) {
      if (zoom) readFrame(F0);
      for (int s = 0; s < (split ? 2 : 1); s++) {
        Side& sd = S[s]; bool tensor = split ? s == 0 : side0tensor;
        if (sd.pending && t >= sd.busyUntil - 1e-9) { CK(cudaMemcpy(sd.shown, sd.idx, nT * 4, cudaMemcpyDeviceToDevice)); sd.pending = false; sd.hasShown = true; }
        if (!sd.pending && t >= sd.busyUntil - 1e-9) {
          if (!zoom) readFrame(f);
          sd.ms = search(s, tensor); sd.runs++; sd.msSum += sd.ms;
          if (sd.ms <= 1e3 / vfps || zoom) { CK(cudaMemcpy(sd.shown, sd.idx, nT * 4, cudaMemcpyDeviceToDevice)); sd.hasShown = true; sd.busyUntil = sd.ms <= 1e3 / vfps ? t : t + sd.ms * 1e-3; }
          else { sd.pending = true; sd.busyUntil = t + sd.ms * 1e-3; }
        }
      }
    }
    CK(cudaDeviceSynchronize()); double tr = now();
    CK(cudaMemset(d_out, 16, (size_t)OW * OH * 3));
    if (split) { int hw = OW / 2, hh = (int)lround((double)hw * rows / cols); int y0 = (OH - hh) / 2;
      render(0, 0, y0, hw - 2, hh, 0, 0, cols, rows); render(1, hw + 2, y0, hw - 2, hh, 0, 0, cols, rows); }
    else if (zoom) { float s = (F1 - F0 > 1) ? (float)(f - F0) / (F1 - F0 - 1) : 1; s = s * s * (3 - 2 * s); float z = powf(zf, s);
      float vw = cols / z, vh = rows / z, cx = cols / 2.f + (zcx - cols / 2.f) * (1 - 1 / z) / (1 - 1 / zf), cy = rows / 2.f + (zcy - rows / 2.f) * (1 - 1 / z) / (1 - 1 / zf);
      render(0, 0, 0, OW, OH, cx - vw / 2, cy - vh / 2, vw, vh); }
    else render(0, 0, 0, OW, OH, 0, 0, cols, rows);
    CK(cudaDeviceSynchronize()); renderMs = (now() - tr) * 1e3;
    CK(cudaMemcpy(outb.data(), d_out, outb.size(), cudaMemcpyDeviceToHost)); fwrite(outb.data(), 1, outb.size(), fout);
    if (fidx) for (int s = 0; s < (split ? 2 : 1); s++) { CK(cudaMemcpy(hshown.data(), S[s].shown, nT * 4, cudaMemcpyDeviceToHost)); fwrite(hshown.data(), 4, nT, fidx); }
    fprintf(fst, "{\"frame\":%d,\"mode\":\"%s\",\"N\":%ld,\"tiles\":%d,\"comparisons\":%.0f,\"ms0\":%.3f,\"ms1\":%.3f,\"render_ms\":%.3f,\"side0\":\"%s\",\"gpus\":%d,\"dedup_tau\":%d,\"dedup_radius\":%d,\"dedup_candidates\":%llu,\"dedup_changed\":%ld}\n",
            f, mode.c_str(), N, nT, (double)nT * N, S[0].ms, split ? S[1].ms : -1.0, renderMs, side0tensor ? "tensor" : "popc", G, ddTau, ddR, lastHits, lastChanged);
  }
  fclose(fout); fclose(fst); if (fidx) fclose(fidx);
  for (int s = 0; s < (split ? 2 : 1); s++) if (S[s].runs)
    fprintf(stderr, "side %d (%s, %d GPU%s%s): %ld searches, mean %.3f ms -> %.2f fps  [N=%ld, tiles=%d, %.3e comparisons/frame]\n", s, (split ? s == 0 : side0tensor) ? "1-bit tensor core" : "CUDA cores", G, G > 1 ? "s" : "", ddTau >= 0 ? ", dedup" : "",
            S[s].runs, S[s].msSum / S[s].runs, 1e3 * S[s].runs / S[s].msSum, N, nT, (double)nT * N);
  return 0;
}
