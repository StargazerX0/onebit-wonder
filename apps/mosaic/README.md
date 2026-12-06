# mosaic: real-time exact photo mosaic

Every frame of a video is cut into tiles (100x56 = 5,600 tiles for a 1280x720 frame), and every tile is replaced by
its **exact** nearest gallery image, searched by brute force over galleries of 1e6, 1e7 and 1e8 images on the H100's
1-bit tensor core. There is no index and no approximation: for every tile the result is the same top-1 (index and
distance) as a CPU brute-force search. Demo video: [`assets/mosaic_demo.mp4`](../../assets/mosaic_demo.mp4)
(1600x896, 24 fps, 62 s).

## How the problem becomes AND + popcount

- A tile, and every gallery image, is reduced to an 8x8 RGB thumbnail = 192 values.
- Each value is quantized to 6 levels (0..5) and written as a 5-bit **thermometer code** (`level` ones followed by
  zeros). 192 x 5 = 960 bits, zero-padded to 1024 bits = 4 BGMMA k256 chunks ([`thermo.h`](thermo.h)).
- For thermometer codes, Hamming(code(a), code(b)) = sum_i |level(a_i) - level(b_i)|, i.e. the Hamming distance
  **is** the L1 distance between the quantized thumbnails (checked exhaustively on random and extreme inputs by
  `tests/test_thermo.cpp`).
- The engine computes c = popcount(q AND g) for every (tile, gallery image) pair with `wgmma ... b1.b1.and.popc`,
  and Hamming = |q| + |g| - 2c. The fused top-1 epilogue keeps, per tile, the gallery image that maximises
  2c - |g| (= minimises Hamming; ties broken by index), in registers.
- The gallery is sorted by code popcount (`build_gallery`), so every 128-image library tile has a near-constant |g|
  and the per-tile bound that lets the epilogue skip most candidates is tight. Library tiles are visited in a
  scattered (multiplicative-permutation) order rather than in popcount order: scanning in popcount order on a real
  gallery keeps improving every tile's running best and keeps the slow path busy (22.2 ms instead of 11.3 ms per
  frame at 1e7 in a development measurement; see `docs/negative_results.md`).

Per frame, the timed work is: frame upload, GPU tiling + encoding, exact top-1 search (and the optional host-side
merge for multi-GPU). Rendering the output (drawing each tile from the matched 32x32 photo, same crop/flip as the
matched thumbnail) is timed separately (`render_ms`, about 0.1 ms); video file I/O is not timed.

## Files

| file | what |
|---|---|
| `mosaic.cu` | the renderer/benchmark (`$BUILD/mosaic`) |
| `build_gallery.cpp` | builds an N-item gallery (8x8 thumbnails + metadata) from 32x32 base images (`$BUILD/build_gallery`) |
| `gen_synth.cpp` | synthetic base images + input clip, no download needed (`$BUILD/gen_synth_mosaic`) |
| `thermo.h`, `variants.h` | thermometer code; crop/flip/brightness variants of a base image (shared by CPU and GPU code) |
| `prepare_gallery.py` | downloads and preprocesses the real gallery photos (see [DATA.md](DATA.md)) |
| `make_demo.py` | renders the demo video (runs `mosaic` per segment, overlays the measured numbers, encodes with ffmpeg) |
| [DATA.md](DATA.md) | real data: sources, licenses, exact download/preprocessing commands |

## Build

```bash
make            # at the repository root; binaries go to $BUILD (default build/)
export BUILD=$PWD/build
```

## Quick run on synthetic data (no download)

`gen_synth_mosaic` writes smooth random 32x32 images in the same `.npy` format as the real base images (1% of them
are planted near-duplicates, used by the dedup quick run) and a short raw RGB24 input clip.

```bash
mkdir -p synth
$BUILD/gen_synth_mosaic synth/img 200000 0.01 1 640 360 8        # out_prefix n dup_fraction seed w h frames
$BUILD/build_gallery synth/img.npy 1000000 synth/gallery_1000000   # 200,000 images x 5 variants
$BUILD/mosaic gallery=synth/gallery_1000000 base=synth/img.npy input=synth/img_clip.rgb w=640 h=360 frames=0:8 \
     grid=60x34 ow=1280 oh=720 mode=tensor out=synth/mosaic_1280x720.rgb stats=synth/stats.jsonl
$BUILD/mosaic gallery=synth/gallery_1000000 base=synth/img.npy input=synth/img_clip.rgb w=640 h=360 frames=0:8 \
     grid=60x34 mode=check
# optional: CUDA-core popcount side by side (mode=split), and an mp4 of the output
$BUILD/mosaic gallery=synth/gallery_1000000 base=synth/img.npy input=synth/img_clip.rgb w=640 h=360 frames=0:8 \
     grid=60x34 ow=1280 oh=720 mode=split out=/dev/null stats=/dev/null
ffmpeg -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i synth/mosaic_1280x720.rgb -pix_fmt yuv420p synth/mosaic.mp4
```

Output of these commands on one H100 (synthetic-data output, shown to check that everything works; it is **not** a
benchmark, and timings vary from run to run):

```
wrote synth/img.npy (200000 x 32x32x3 uint8: 198000 random + 2000 planted near-duplicates), synth/img_planted.txt, synth/img_clip.rgb (8 frames of 640x360 RGB24)
base images: 200000, gallery: 1000000, variants per image used: 5
wrote synth/gallery_1000000.thumbs / .meta
gallery 1000000 items loaded+encoded on 1 GPU(s) in 0.7 s
side 0 (1-bit tensor core, 1 GPU): 8 searches, mean 0.723 ms -> 1383.29 fps  [N=1000000, tiles=2040, 2.040e+09 comparisons/frame]
gallery 1000000 items loaded+encoded on 1 GPU(s) in 0.7 s
CHECK N=1000000 tiles=2040 frames=8: tensor-core vs CUDA-core top-1 mismatches: 0 of 16320; tensor-core vs CPU brute force (from thumbnails, L1 via thermometer code): 0 of 512 -> PASS
gallery 1000000 items loaded+encoded on 1 GPU(s) in 0.9 s
side 0 (1-bit tensor core, 1 GPU): 8 searches, mean 0.783 ms -> 1277.43 fps  [N=1000000, tiles=2040, 2.040e+09 comparisons/frame]
side 1 (CUDA cores, 1 GPU): 8 searches, mean 16.906 ms -> 59.15 fps  [N=1000000, tiles=2040, 2.040e+09 comparisons/frame]
```
and one JSON line per output frame in `synth/stats.jsonl`, e.g.
```
{"frame":0,"mode":"tensor","N":1000000,"tiles":2040,"comparisons":2040000000,"ms0":0.723,"ms1":-1.000,"render_ms":0.065,"side0":"tensor","gpus":1,"dedup_tau":-1,"dedup_radius":2,"dedup_candidates":0,"dedup_changed":0}
```
`mode=check` exits with status 1 if anything differs.

## `mosaic` options

```
mosaic key=value ...
  gallery=<prefix>  base=<base images .npy>  input=<raw rgb24>  w=1280 h=720  frames=F0:F1  grid=100x56
  out=<raw rgb24 output, appended>  stats=<jsonl, appended>  ow=1600 oh=896  idx=<uint32 tile indices per frame, appended>
  mode=tensor|popc|split|zoom|check   fps=24 (video clock for the real-time simulation)   smooth=<tau, -1 = off>
  zoom=cx,cy,factor   gpus=0,1,..   dedup=tau,radius[,sub]   ncpu=64 (mode=check: CPU-checked tiles per frame)
```
- `mode=tensor`: 1-bit tensor core. `mode=popc`: the same exact search with 64-bit `popc(a & b)` on CUDA cores
  (`kernels/popc_baseline.cuh`). `mode=split`: both side by side on the same GPU. `mode=zoom`: freeze frame F0 and
  zoom into it over F1-F0 output frames. `mode=check`: for every frame, compare tensor-core and CUDA-core top-1
  (index and distance) on every tile, and a CPU brute force (re-encoding every gallery thumbnail) on `ncpu` tiles.
- Real-time simulation: an engine starts a new search when it is idle, and its result becomes visible only after its
  *measured* GPU time has passed on the video clock (`fps`). That is how the slow CUDA-core side is shown in the video.
- `gpus=`: the gallery is split into contiguous slices, one per GPU; every GPU searches its slice and the per-tile
  top-1 keys are merged on the host (`mode=tensor|zoom` only).
- `smooth=tau`: temporal smoothing; a tile keeps the previous frame's image if it is within `tau` of the new optimum.
- `dedup=tau,radius[,sub]`: **optional, not exact top-1.** A tile whose best image comes from the same source photo
  as a tile within `radius` may take another image whose distance is within `tau` of its optimum. Candidates come
  from a second, thresholded pass over a pseudo-random 1/`sub` of the gallery (default 16). Off by default; the
  segment of the demo video that uses it is labelled as such.

## Real data

See [DATA.md](DATA.md) for the gallery photos (Megalith-10m: public-domain / CC0 / US-government Flickr photos; the
link list is MIT) and the input clip (Big Buck Bunny, CC BY 3.0, (c) Blender Foundation), including license quotes
and exact commands. Files used below, all in `$DATA`:

- `base32_clean.npy`: (8948814, 32, 32, 3) uint8, the downloaded photos after near-duplicate removal by `apps/dedup`
  (9,151,755 downloaded -> 8,948,814 kept).
- `input_clip_1280x720.rgb`: 480 frames of 1280x720 RGB24.

Galleries (an item = base photo x variant; variants in priority order: whole image, whole image h-flipped, then
24x24 crops at 9 offsets with and without flip, then 16x16 crops, then brightness-scaled copies; see
`build_gallery.cpp`):

| gallery | made of | variants per photo |
|---|---|---|
| 1e6 | the first 1,000,000 cleaned photos, whole image | 1 (1,000,000 different real photos) |
| 1e7 | all 8,948,814 photos whole + 1,051,186 of them h-flipped | up to 2 |
| 1e8 | all 8,948,814 photos x 11 variants + 1,563,046 of them x a 12th (whole/flip, 24x24 crops x flip) | up to 12 |

So the 1e8 gallery is **8,948,814 real photos x up to 12 crop/flip variants**, not 1e8 different photos, and the
1e7 gallery is the photos x 2 (whole, h-flip). Disk and memory: `.thumbs` = 192 B/item (19.2 GB at 1e8;
`build_gallery` holds two copies in RAM while sorting), `.meta` = 4 B/item. On the GPU at 1e8: 12.8 GB of codes,
~0.6 GB popcounts/metadata, plus the base photos for rendering (8,948,814 x 3,072 B = 27.5 GB, on the first GPU).

```bash
for N in 1000000 10000000 100000000; do $BUILD/build_gallery $DATA/base32_clean.npy $N $DATA/galleryc_$N; done
M="base=$DATA/base32_clean.npy input=$DATA/input_clip_1280x720.rgb out=/dev/null"
$BUILD/mosaic gallery=$DATA/galleryc_1000000   $M frames=0:96    grid=60x34  mode=tensor stats=s1.jsonl gpus=0
$BUILD/mosaic gallery=$DATA/galleryc_10000000  $M frames=96:216  grid=100x56 mode=tensor stats=s2.jsonl gpus=0
$BUILD/mosaic gallery=$DATA/galleryc_100000000 $M frames=216:336 grid=100x56 mode=tensor stats=s3.jsonl gpus=0
$BUILD/mosaic gallery=$DATA/galleryc_100000000 $M frames=336:480 grid=100x56 mode=tensor stats=s3m.jsonl gpus=0,1,2,3,4,5,6,7
$BUILD/mosaic gallery=$DATA/galleryc_10000000  $M frames=336:480 grid=100x56 mode=split stats=s4.jsonl gpus=0   # vs CUDA cores
$BUILD/mosaic gallery=$DATA/galleryc_100000000 $M frames=0:240   grid=100x56 mode=split stats=s5.jsonl gpus=0
$BUILD/mosaic gallery=$DATA/galleryc_10000000  $M frames=0:20    grid=100x56 mode=check                         # correctness
# the whole demo video (needs numpy, Pillow, ffmpeg with libx264; writes mosaic_demo.mp4 + mosaic_demo_stats.json)
python3 apps/mosaic/make_demo.py --data $DATA --gpu 0 --out mosaic_demo.mp4
```

Expected output: in `mode=tensor`/`split`, `mosaic` prints the gallery load time and one summary line per side, in
the same format as in the synthetic run above; `mode=check` prints, for the 1e7 gallery
(`results/mosaic_check_clean_1e7.txt`):
```
gallery 10000000 items loaded+encoded on 1 GPU(s) in 10.6 s
CHECK N=10000000 tiles=5600 frames=20: tensor-core vs CUDA-core top-1 mismatches: 0 of 112000; tensor-core vs CPU brute force (from thumbnails, L1 via thermometer code): 0 of 1280 -> PASS
```

## Measured results

Hardware: NVIDIA H100 80GB HBM3 (1 GPU, or 8 for the multi-GPU rows), driver 550.90.07, CUDA 12.4
(`results/hardware.txt`). Measured 2026-12-06. ms/frame = frame upload + GPU tile encoding + exact top-1 search.

**Final gallery** (8,948,814 de-duplicated photos; galleries as in the table above). Measured while rendering the
demo video; raw file `results/mosaic_demo_stats.json`, written by `make_demo.py`. It holds, per video segment, the
measured time of the most recent search at the segment's last frame (the value shown on the closing summary card):
keys `s1`, `s2`, `s3`, `s3m`, `s7`: `[N, tiles, ms, GPUs]`; `s4`, `s5` (split screen): `[N, tiles, tensor-core ms,
CUDA-core ms]`.

| gallery | tiles/frame | 1-bit tensor core | CUDA-core popcount (same GPU) | speed-up |
|---|---|---|---|---|
| 1e6 | 2,040 (60x34) | 1.01 ms (s1) | - | - |
| 1e7 | 5,600 (100x56) | 11.13 ms, 90 fps (s2); 11.29 ms in the split segment (s4) | 438.7 ms (s4) | 39x |
| 1e8 | 5,600 | 105.2 ms, 9.5 fps (s3, s5) | 4,421 ms (s5) | 42x |
| 1e8, 8x H100 | 5,600 | 14.32 ms, 70 fps (s3m) | - | 7.3x vs. 1 GPU |
| 1e8, 8x H100, optional `dedup=4,2,16` (not exact) | 5,600 | 23.26 ms (s7, a single frame) | - | - |

Correctness on the final gallery: `mode=check` at 1e7 over 20 frames: 0 of 112,000 tiles differ between tensor core
and CUDA cores, 0 of 1,280 differ from the CPU brute force (`results/mosaic_check_clean_1e7.txt`).

**Earlier gallery** (built from the first 951,265 downloaded photos, before the full download and before
de-duplication; its 1e8 gallery used 106 crop/flip/brightness variants per photo). Means over all searches of each video segment, raw file
`results/mosaic_render_run1.log`:

| gallery | tiles/frame | 1-bit tensor core | CUDA-core popcount | speed-up |
|---|---|---|---|---|
| 1e6 | 2,040 | 0.90 ms (1,106 fps) | - | - |
| 1e7 | 5,600 | 11.3 ms (88 fps) | 438 ms | 38x |
| 1e8 | 5,600 | 108.6 ms (9.2 fps; 5.2e12 tile-image comparisons/s) | 4,430 ms | 41x |

A second render log with the multi-GPU segment, `results/mosaic_render_run2.log`, gives segment means of 0.97 ms
(1e6), 11.07 ms (1e7), 105.0 ms (1e8), **14.72 ms (68 fps) on 8 GPUs at 1e8** over 144 searches, and 439 / 4,436 ms
for the CUDA-core version. The per-segment means are the more robust figures; the JSON above holds single
last-frame values.

Correctness on the earlier gallery (`results/mosaic_check.txt`): tensor core vs. CUDA cores 0 mismatches on 1e6
(480 frames, 979,200 tiles), 1e7 (20 frames, 112,000 tiles) and 1e8 (3 frames, 16,800 tiles); vs. CPU brute force
0 mismatches on 30,720 / 1,280 / 192 tiles.

## Limitations

- **Multi-GPU is not linear**: 8 GPUs give 7.3x at 1e8 (105.2 -> 14.32 ms). Every GPU uploads and encodes the frame
  itself and the per-tile top-1 keys are merged on the host; the first GPU also holds all base photos for rendering.
- **The 1e8 gallery is 8,948,814 real photos x up to 12 crop/flip variants** (1e7: x 2), not 1e8 distinct photos.
  Variants of the same photo look alike, so the result is less varied than with 1e8 distinct photos would be.
- **Exact top-1 repeats images**: large flat areas (sky) pick the same image for many neighbouring tiles; that is
  what exact top-1 means. The `dedup=` option reduces it but is **not exact top-1** any more (and costs time:
  23.3 ms vs 14.3 ms with 8 GPUs).
- "Exact" is exact for the defined metric: L1 on 8x8 thumbnails quantized to 6 levels per channel. It is not a
  perceptual similarity.
- 1e8 at 5,600 tiles is 9.5 fps on one GPU, i.e. not real time at 24 fps; real-time at 1e8 needs 8 GPUs.
- The timings exclude video decoding/encoding and file I/O, and the one-time gallery load + encode (10.6 s at 1e7,
  `results/mosaic_check_clean_1e7.txt`).
- Batch only: each frame is one batch of 2,040-5,600 queries. Much smaller batches against a 1e8 gallery would be
  limited by HBM bandwidth (see `docs/engine.md`).
