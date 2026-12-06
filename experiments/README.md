# Experiments

Three measured experiments with the bitcore engine whose conclusions are mixed or negative. They are kept here, with
their code, data recipes and raw results, because the negative parts are as informative as the positive ones. They
are not headline applications (those are in `apps/`).

| experiment | question | conclusion |
|---|---|---|
| [`orb/`](orb/README.md) | Exact brute-force ORB descriptor matching against a whole map for relocalization (KITTI odometry 00/02/05/06) | **Partly holds.** Identical to CPU brute force and 18–52x faster, but CPU binary HNSW at ~80% descriptor recall gives almost the same place-recognition quality: exactness itself adds no quality. |
| [`textdedup/`](textdedup/README.md) | Exact all-pairs near-duplicate join over 1-bit MinHash signatures of 10M C4 documents | **Holds, but not faster than MinHash-LSH** (which however misses 8–37% of J ≥ 0.8 pairs); the value is exact auditing. |
| [`bitlinear/`](bitlinear/README.md) | BitNet-style ternary linear layer on the 1-bit tensor core | **Does not pay off:** 0.65x of cuBLAS FP16 with 8-bit activations, 1.2–1.5x only with 1-bit activations. |

## Headline numbers

GPU: 1x NVIDIA H100 80GB HBM3, CUDA 12.4. CPU baselines: 2x Intel Xeon Platinum 8481C (104 cores), shared with
other jobs during the measurements (thread counts and load are given in each README). All measured 2026-12-06.

| experiment | engine (1x H100) | strongest baseline (same machine) | raw file |
|---|---|---|---|
| orb | exact top-2 of 2000 query descriptors vs 0.8–7.0 M map descriptors + voting: 0.98–2.68 ms/frame latency, 0.67–2.37 ms/frame batch | CPU AVX-512 exact brute force (32 threads): 18.1–140.2 ms/frame latency; FAISS binary HNSW ef = 16 (32 threads): 1.2–3.6 ms/frame batch at 77–89% descriptor recall, same R@1 within ~0.01; DBoW2 bag of words (1 thread): 1.17–1.58 ms/frame | `results/orb_bitcore.csv`, `results/orb_baselines.csv` |
| orb (variant) | radius-limited top-k: 0.76–5.79 ms/frame latency, ~2x slower than default on 00/02/05 | – | `results/orb_bitcore_radius.csv` |
| textdedup | 5.0×10¹³ pairs (10M x 1024-bit) at Hamming ≤ 102 in 12.74 s (3.9×10¹² pairs/s); 6,727,772 hits, 3,945,335 after removing degenerate signatures | MinHash-LSH, 16 threads: 1.2–8.7 s (bucket + verify), recall at J ≥ 0.80 0.632–0.924, at J ≥ 0.85 0.826–0.999 | `results/textdedup_allpairs.csv`, `results/textdedup_allpairs_10M.txt`, `results/textdedup_lsh.csv`, `results/textdedup_recall.csv` |
| bitlinear | 65536 x 2560 x 2560, ternary W: 2.78e14 MAC/s at 8-bit activations, 5.23e14 at 1-bit; binary W x 1-bit: 5.77e14 | cuBLAS FP16: 3.7–4.3e14 MAC/s; INT8 wgmma register-level peak 9.71e14 MAC/s | `results/bitlinear.csv`, `results/microbench_int8.csv` |

## Build

```bash
make experiments      # from the repo root -> $BUILD/orb_reloc bitlinear minhash minhash_lsh liborbcpu.so
```

Extra dependencies beyond the core build: cuBLAS (`bitlinear`), zlib (`minhash`), a CPU with AVX-512 VPOPCNTDQ
(`liborbcpu.so`, `minhash_lsh`), and for the Python baselines numpy, OpenCV (`opencv-python-headless`) and
`faiss-cpu`. `textdedup` also uses `$BUILD/allpairs` from `apps/allpairs` (built by `make`).

Each README has a synthetic quick run that needs no download (`orb/make_synth.py`, `textdedup/make_synth_c4.py`;
`bitlinear` is synthetic throughout), the exact commands for the full runs, and a **Conclusion / limitations**
section.

## Data and licenses

No data is included in this repository; each experiment documents how to download it.

| data | used by | license |
|---|---|---|
| KITTI odometry (grayscale images + poses) | orb | CC BY-NC-SA 3.0 (non-commercial; derived descriptor files fall under the same terms) |
| ORBvoc.txt vocabulary from ORB-SLAM2 | orb, BoW baseline only | GPLv3 (with the ORB-SLAM2 repository); used only as a baseline input, not included |
| C4 `en` (allenai/c4), first 10M documents | textdedup | ODC-By (plus Common Crawl terms of use) |
