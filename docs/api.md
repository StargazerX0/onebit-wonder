# Calling the engine from your own code

The engine is header-only. Include one header from a `.cu` file and compile with `nvcc -arch=sm_90a`:

```cpp
#include "kernels/bitcore.cuh"        // engine: bc_launch<MODE>(), BcParams, bc::pack_tiles()
#include "kernels/bitcore_topk.cuh"   // optional: exact top-k driver bc_topk()
```

```bash
nvcc -O3 -std=c++17 -arch=sm_90a -Xcompiler -fopenmp,-march=native -o my_search my_search.cu
```

A complete program is [`examples/top1_search.cu`](../examples/top1_search.cu) (built by `make` as
`$BUILD/example_top1`). How the kernel works is described in [engine.md](engine.md).

## The five steps

```cpp
// 1. Your data, "natural" layout: n vectors of nb = ceil(K/8) bytes, bit k of a vector = (byte[k/8] >> (k%8)) & 1.
const int kc = bc::kc_of(K);                       // 256-bit chunks; K is zero-padded to kc*256

// 2. Sort the library by popcount (keep the permutation to map results back to your ids).
//    Not needed for correctness, but the epilogue bounds are only tight on a sorted library (4x faster on random codes).

// 3. Pack into tile order and build the popcount tables.
std::vector<uint8_t> libTiles, qryTiles;
bc::pack_tiles(lib, N, nb, nb, kc, bc::LIB_TILE, libTiles);   // 128 vectors per library tile
bc::pack_tiles(qry, M, nb, nb, kc, bc::Q_TILE,   qryTiles);   //  64 vectors per query tile
int nLibTiles = (N + 127) / 128, nQTiles = (M + 63) / 64;
std::vector<uint16_t> libPop(nLibTiles * 128, 0xFFFF);        // |l| per library vector; padding = 0xFFFF
std::vector<int> tileBmin(nLibTiles, 1 << 20);                // min |l| per library tile (real vectors only)

// 4. Upload, fill BcParams, launch.
BcParams p{};
p.lib = d_libTiles; p.qry = d_qryTiles; p.libPop = d_libPop; p.tileBmin = d_tileBmin;
p.nLib = N; p.nQ = M; p.nLibTiles = nLibTiles; p.nQTiles = nQTiles; p.kc = kc;
p.LG = bc::pick_LG(kc, /*W=*/1, /*cap=*/2);
p.best = d_best;                                   // M x u64, zero-initialised
bc_launch<BC_TOP1>(p, /*W=*/1);                    // asynchronous; synchronise before reading results

// 5. Decode (top-1): Hamming = |q| - ((best[q] >> 32) - BC_KEY_BIAS),  index = 0xFFFFFFFF - (uint32_t)best[q]
```

`bc_launch<MODE>(p, W, stream)` returns `cudaGetLastError()` after the launch. `W` is the number of warpgroups per
CTA (1..4); `p.LG` must be a multiple of `W` (use `bc::pick_LG`). `W = 1, LG = 2` is the fastest shape for search.

## Modes

| mode | computes | inputs beyond the common ones | output |
|---|---|---|---|
| `BC_TOP1` | nearest library vector in Hamming distance, per query | `best` (zeroed) | `best[q]` key, see below |
| `BC_THRESH` | all pairs with `alpha*c >= beta*(|q|+|l|) - gamma` | `qRa`, `alpha`, `beta`, `out`, `outCount` (zeroed), `outCap`, optional `triangular` | `BcHit{q, l, c}` list + count |
| `BC_TOPK` | exact top-k per query; use `bc_topk()` | see below | sorted keys per query |
| `BC_DENSE` | the full `M x N` matrix of `c` (testing, small sizes) | `dense` | `dense[q*N + l] = c` |
| `BC_NONE` | nothing (tensor-core work only, for benchmarking) | | |

`c = popcount(q AND l)` throughout. Library indices in outputs are positions in the (sorted) library you packed.

### `BC_TOP1`

`best[q]` must be 0 before the first launch. The kernel maximises the key
`(2c - |l| + BC_KEY_BIAS) << 32 | (0xFFFFFFFF - l)`: maximum key = minimum Hamming distance, ties resolved to the
lowest library index. Launching again without clearing `best` continues the same search (for example over another
library chunk with `libIdx0` set, or on another GPU followed by a host-side `max` of the keys).

### `BC_THRESH`

`qRa` has one `int` per query row *including padding rows* (`nQTiles * 64` entries): `beta*|q| - gamma` for real
queries and `1 << 30` for padding rows.

| predicate | `alpha` | `beta` | `qRa[q]` |
|---|---|---|---|
| Tanimoto `>= num/den` | `num + den` | `num` | `num * |q|` |
| Hamming `<= T` | 2 | 1 | `|q| - T` |
| `c >= t` | 1 | 0 | `t` |

Every hit increments `*outCount`; the first `outCap` hits are stored in `out`. If `*outCount > outCap` the list is
incomplete (the count is still right): rerun that launch with a larger buffer. For a self-join set
`triangular = 1` and pass the same vectors as queries and library; only `q < l` is emitted. Hit order is not
deterministic.

### Exact top-k

```cpp
int cap = bc_topk_cap(k);                          // candidate slots per query
// device buffers: d_buf  M*cap u64,  d_thr  M u64,  d_cnt  M u32,  d_ra  nQTiles*64 int,  d_ovf  1 u32
unsigned overflowed = bc_topk(p, k, cap, d_buf, d_thr, d_cnt, d_ra, d_ovf, /*W=*/1);
// result: d_buf[q*cap + i], i < k, ascending.  key = (|l| - 2c + BC_KEY_BIAS) << 32 | l
//         Hamming = |q| + (int)(key >> 32) - BC_KEY_BIAS,   index = (uint32_t)key
```

The result is identical to a CPU sort by (Hamming, index). A non-zero return value is the number of queries whose
candidate buffer overflowed (many identical library vectors): retry with a larger `cap`, as `tests/test_topk.cu`
does. Passing host popcounts `qpop` and a `radius` restricts the search to Hamming `<= radius`.

## Large libraries, chunks and several GPUs

- A launch covers `nLibTiles` tiles starting at `p.lib`. To scan a library in chunks, point `lib`, `libPop`,
  `tileBmin` at the chunk, set `nLib` / `nLibTiles` to the chunk size and `libIdx0` to the global index of the
  chunk's first vector; outputs then carry global indices. `apps/allpairs/allpairs.cu` does this to bound the hit
  buffer per launch.
- Several GPUs: give each GPU a slice of the library and all queries, launch on each, merge on the host (`max`
  of top-1 keys, concatenation of hit lists, merge of top-k lists). See `apps/mosaic/mosaic.cu` and
  `apps/allpairs/allpairs.cu`.

## The example

`examples/top1_search.cu` plants every query as a noisy copy of a random library vector, runs `BC_TOP1`, maps the
result back through the sort permutation and checks the first 64 queries against a brute-force CPU scan.

```bash
make                                  # or: make BUILD=/some/dir
$BUILD/example_top1                   # [N=1000000] [M=4096] [K=1024]
```

Output on one H100 (the timing of a 1 ms launch is not a benchmark; use `bench_engine` for that):

```
query 0: nearest library id 799594, Hamming distance 51 (planted id 799594)
query 1: nearest library id 109596, Hamming distance 49 (planted id 109596)
query 2: nearest library id 870142, Hamming distance 51 (planted id 870142)
N=1000000 M=4096 K=1024: 1.063 ms, 3.852e+12 exact comparisons/s
planted neighbour recovered for 4096 / 4096 queries; CPU check of 64 queries: ok
```

## Things to know

- All device buffers are plain `cudaMalloc` memory; the engine allocates nothing.
- The kernel needs up to 227 KB of dynamic shared memory per CTA and an `sm_90a` device.
- `ptxas` prints an informational C7511 message for the `PIPE = true` template instantiations when a program
  instantiates them (the benchmark does); that variant is off by default and documented in
  [negative_results.md](negative_results.md).
- Padding: query rows beyond `nQ` and library columns beyond `nLib` are computed (they are zero vectors) but never
  reported.
