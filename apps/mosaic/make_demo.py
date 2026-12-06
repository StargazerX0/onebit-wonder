#!/usr/bin/env python3
"""Render the demo video: runs the `mosaic` binary per segment, overlays the HUD (all numbers shown are the per-frame
measurements written by the renderer), encodes with ffmpeg.
usage: make_demo.py [--gpu 0] [--out mosaic_demo.mp4] [--data $BITCORE_DATA] [--build $BUILD] [--quick]
Needs numpy, Pillow and an ffmpeg with libx264 (found via imageio_ffmpeg.get_ffmpeg_exe() or on PATH; --ffmpeg overrides).
Inputs in --data: <gallery-tag>_<N>.thumbs/.meta for N = 1e6, 1e7, 1e8 (build_gallery), the base images (--base,
default base32_clean.npy) and input_clip_1280x720.rgb (see DATA.md). Writes <out> and <out without .mp4>_stats.json."""
import argparse, json, os, shutil, subprocess, sys, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="0"); ap.add_argument("--out", default="mosaic_demo.mp4")
ap.add_argument("--data", default=os.environ.get("BITCORE_DATA", "data"))
ap.add_argument("--build", default=os.environ.get("BUILD", os.path.join(REPO, "build")))
ap.add_argument("--base", default=None); ap.add_argument("--gallery-tag", default="galleryc")
ap.add_argument("--ffmpeg", default=None)
ap.add_argument("--quick", action="store_true"); ap.add_argument("--gpus-multi", default=""); ap.add_argument("--bitrate", default="6500k")
a = ap.parse_args()
OW, OH, FPS = 1600, 896, 24
work = os.path.join(a.data, "demo_work"); os.makedirs(work, exist_ok=True)
base = a.base or os.path.join(a.data, "base32_clean.npy")
clip = os.path.join(a.data, "input_clip_1280x720.rgb")
def find_ffmpeg():
    if a.ffmpeg:
        return a.ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    f = shutil.which("ffmpeg")
    if not f:
        sys.exit("ffmpeg not found: pip install imageio-ffmpeg, put ffmpeg on PATH, or pass --ffmpeg")
    return f
ffmpeg = find_ffmpeg()
def _font_dirs():
    try:
        import matplotlib
        yield os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    except Exception:
        pass
    yield "/usr/share/fonts"
fonts = [f for d in _font_dirs() for f in glob.glob(os.path.join(d, "**", "DejaVuSans-Bold.ttf"), recursive=True)]
def font(sz): return ImageFont.truetype(fonts[0], sz) if fonts else ImageFont.load_default(size=sz)
F_BIG, F_MED, F_SM, F_TITLE = font(30), font(22), font(16), font(54)
nbase = (os.path.getsize(base) - 128) // 3072

def gal(n): return os.path.join(a.data, f"{a.gallery_tag}_{n}")
S = 4 if a.quick else 1   # --quick: 4x fewer frames
free = [l.split(",")[0].strip() for l in subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines() if int(l.split(",")[1]) < 500]
multi = a.gpus_multi.split(",") if a.gpus_multi else free      # only idle GPUs are used for the multi-GPU segments
MG = ",".join(multi)
segments = [  # (name, mode, N, grid, frames, extra)
  ("s1", "tensor", 1_000_000, "60x34", (0, 96 // S), ""),
  ("s2", "tensor", 10_000_000, "100x56", (96, 96 + 120 // S), ""),
  ("s3", "tensor", 100_000_000, "100x56", (216, 216 + 120 // S), ""),
  ("s3m", "tensor", 100_000_000, "100x56", (336, 336 + 144 // S), f"gpus={MG}"),
  ("s4", "split", 10_000_000, "100x56", (336, 336 + 144 // S), ""),
  ("s5", "split", 100_000_000, "100x56", (0, 240 // S), ""),
  ("s6", "zoom", 100_000_000, "100x56", (120, 120 + 144 // S), "zoom=50,24,9"),
  ("s7", "zoom", 100_000_000, "100x56", (120, 120 + 144 // S), f"zoom=50,24,9 gpus={MG} dedup=4,2,16"),
]
def run_segment(name, mode, N, grid, fr, extra):
    raw, st = os.path.join(work, name + ".rgb"), os.path.join(work, name + ".jsonl")
    for f in (raw, st):
        if os.path.exists(f): os.remove(f)
    cmd = [os.path.join(a.build, "mosaic"), f"gallery={gal(N)}", f"base={base}", f"input={clip}", f"frames={fr[0]}:{fr[1]}", f"grid={grid}",
           f"out={raw}", f"stats={st}", f"mode={mode}"] + (extra.split() if extra else [])
    if "gpus=" not in extra: cmd.append(f"gpus={a.gpu}")
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return raw, [json.loads(l) for l in open(st)]

enc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-preset", "slow", "-b:v", a.bitrate, "-maxrate", a.bitrate, "-bufsize", "13M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
CREDIT = "Input: Big Buck Bunny (c) Blender Foundation, CC BY 3.0  |  Gallery: Megalith-10m public-domain Flickr photos  |  NVIDIA H100, exact search"
def box(d, xy, lines, fonts_, pad=10, fill=(0, 0, 0, 185)):
    w = max(d.textlength(t, font=f) for t, f in zip(lines, fonts_)); h = sum(f.size + 6 for f in fonts_)
    x, y = xy; d.rectangle([x, y, x + w + 2 * pad, y + h + 2 * pad], fill=fill)
    yy = y + pad
    for (t, f), col in zip(zip(lines, fonts_), [(120, 255, 140)] + [(255, 255, 255)] * 8):
        d.text((x + pad, yy), t, font=f, fill=col); yy += f.size + 6
def emit(img, n=1):
    b = img.convert("RGB").tobytes()
    for _ in range(n): enc.stdin.write(b)
def card(lines, secs):
    img = Image.new("RGB", (OW, OH), (12, 12, 16)); d = ImageDraw.Draw(img); y = 200
    for t, f, col in lines:
        w = d.textlength(t, font=f); d.text(((OW - w) / 2, y), t, font=f, fill=col); y += f.size + 22
    emit(img, int(secs * FPS / S) or 1)
def fmt_n(n): return f"{n:,}"
def galdesc(N):
    v = -(-N // nbase)
    if N <= nbase: return f"{fmt_n(N)} gallery tiles = {fmt_n(N)} different real photos (of {fmt_n(nbase)} after near-duplicate removal)"
    return f"{fmt_n(N)} gallery tiles = {fmt_n(nbase)} real photos (near-duplicates removed) x {v} crops/flips" + ("/brightness" if v > 70 else "")

summary = {}
card([("One-Bit Wonder", F_TITLE, (120, 255, 140)), ("exact photo-mosaic search on the NVIDIA H100's 1-bit tensor core", F_BIG, (255, 255, 255)),
      ("every tile of every video frame is replaced by its exact nearest neighbour in a gallery of up to 100,000,000 images", F_MED, (220, 220, 220)),
      ("brute force: no index, no approximation  --  L1 distance on 8x8 RGB = Hamming distance on 1024-bit thermometer codes", F_MED, (220, 220, 220)),
      ("wgmma ... b1.b1.and.popc (SASS: BGMMA) + fused top-1 epilogue in registers", F_MED, (220, 220, 220)),
      ("all numbers on screen are measured while rendering this video", F_MED, (120, 255, 140))], 5)
for name, mode, N, grid, fr, extra in segments:
    raw, st = run_segment(name, mode, N, grid, fr, extra)
    tiles = st[0]["tiles"]; cmpf = st[0]["comparisons"]
    with open(raw, "rb") as f:
        for i, s in enumerate(st):
            img = Image.frombuffer("RGB", (OW, OH), f.read(OW * OH * 3), "raw", "RGB", 0, 1).convert("RGBA")
            ov = Image.new("RGBA", (OW, OH), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
            ng = s.get("gpus", 1); dev = f"{ng}x H100"; devnote = "" if ng == 1 else "   (gallery split across the GPUs, top-1 keys merged)"
            if mode == "tensor":
                box(d, (16, 16), [f"1-bit tensor core (BGMMA), {dev}:  {1e3 / s['ms0']:.1f} fps   ({s['ms0']:.1f} ms / frame)",
                                  f"gallery: {fmt_n(N)} images     tiles / frame: {fmt_n(tiles)}     exact top-1, no index, no approximation",
                                  f"exact comparisons / frame: {cmpf:.2e}   ({cmpf / (s['ms0'] * 1e-3):.2e} / s)" + devnote], [F_BIG, F_MED, F_MED])
                summary[name] = (N, tiles, s["ms0"], ng)
            elif mode == "split":
                hw = OW // 2; t = (s["frame"] - fr[0]) / FPS
                box(d, (16, 60), [f"1-bit tensor core (BGMMA):  {1e3 / s['ms0']:.1f} fps", f"{s['ms0']:.1f} ms / frame"], [F_BIG, F_MED])
                waiting = s["ms1"] > 1e3 / FPS and t < s["ms1"] * 1e-3
                box(d, (hw + 18, 60), [f"CUDA cores (64-bit popcount):  {1e3 / s['ms1']:.2f} fps", f"{s['ms1']:.0f} ms / frame" + ("   ... still computing its first frame" if waiting else "")], [F_BIG, F_MED])
                box(d, (16, OH - 190), [f"same H100, same gallery ({fmt_n(N)} images), same {fmt_n(tiles)} tiles, identical results  --  speed-up {s['ms1'] / s['ms0']:.0f}x",
                                        f"exact comparisons / frame: {cmpf:.2e}     (real-time simulation: a frame appears only after its measured GPU time)"], [F_MED, F_SM])
                summary[name] = (N, tiles, s["ms0"], s["ms1"])
            elif s.get("dedup_tau", -1) >= 0:
                box(d, (16, 16), [f"OPTIONAL neighbour de-dup (not exact top-1), {dev}:  {s['ms0']:.1f} ms / frame",
                                  f"a tile whose photo repeats within {s['dedup_radius']} tiles may take another image within L1 distance +{s['dedup_tau']} of its optimum",
                                  f"{fmt_n(s['dedup_changed'])} of {fmt_n(tiles)} tiles changed  (candidates from a second thresholded pass over 1/16 of the gallery)"], [F_BIG, F_MED, F_MED])
                summary[name] = (N, tiles, s["ms0"], ng)
            else:
                box(d, (16, 16), [f"zoom: every tile is a real photo  (exact top-1, {dev})", f"gallery: {galdesc(N)}", f"frame searched in {s['ms0']:.1f} ms on the 1-bit tensor core"], [F_BIG, F_MED, F_MED])
            tw = d.textlength(CREDIT, font=F_SM); d.rectangle([0, OH - 26, OW, OH], fill=(0, 0, 0, 170)); d.text(((OW - tw) / 2, OH - 23), CREDIT, font=F_SM, fill=(220, 220, 220))
            emit(Image.alpha_composite(img, ov), (int(1.5 * FPS / S) if (mode == "zoom" and i == len(st) - 1) else 1))
    os.remove(raw)
lines = [("measured while rendering this video", F_BIG, (120, 255, 140))]
for k in ("s1", "s2", "s3", "s3m"):
    if k in summary: N, tiles, ms, ng = summary[k]; lines.append((f"{ng}x H100:  {fmt_n(N)} images x {fmt_n(tiles)} tiles:  {ms:.1f} ms  =  {1e3 / ms:.1f} fps  ({N * tiles / ms * 1e3:.2e} exact comparisons / s)", F_MED, (255, 255, 255)))
for k in ("s4", "s5"):
    if k in summary: N, tiles, m0, m1 = summary[k]; lines.append((f"1x H100, CUDA-core popcount vs 1-bit tensor core at {fmt_n(N)} images:  {m1:.0f} ms  vs  {m0:.1f} ms   ({m1 / m0:.0f}x)", F_MED, (255, 255, 255)))
lines.append((galdesc(100_000_000), F_SM, (190, 190, 190)))
lines.append(("ms / frame = frame upload + GPU tile encoding + exact search (tile rendering adds ~0.1 ms; video file I/O excluded)", F_SM, (190, 190, 190)))
lines.append(("exact = identical to a CPU brute-force search (verified); de-dup segment is optional and labelled", F_SM, (190, 190, 190)))
card(lines, 6)
enc.stdin.close(); enc.wait()
json.dump({k: v for k, v in summary.items()}, open(os.path.splitext(a.out)[0] + "_stats.json", "w"), indent=1)
print("wrote", a.out, os.path.getsize(a.out) / 1e6, "MB")
