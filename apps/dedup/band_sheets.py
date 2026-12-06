#!/usr/bin/env python3
"""usage: band_sheets.py <pairs.bin> <images.npy> <N> [--outdir <this dir>/samples/bands] [--seed 0] [--per-band 24]
                        [--cols 6] [--px 96] [--bands 0-4,6-12,14-20,22-28,30-36,38-44,46-52,54-64]
                        [--hashes hashes.bin [--force]]

Threshold-choice helper. For each Hamming band [lo,hi] (inclusive) draw --per-band random pairs (uniformly,
fixed seed, without replacement; all of them if the band has fewer) from the exact pair list and write one contact sheet
<outdir>/band_LO_HI.png (LO/HI zero-padded to 2 digits). Each cell = the two 32x32 thumbnails side by side, each
upscaled to px x px (LANCZOS), with the distance and the two row ids underneath; --cols cells per row, cells sorted by
distance. Only pairs with both rows < N are considered; images are read from the mmap'ed npy (rows < N only).
--hashes: re-hash every displayed image (numpy pHash, same as phash.cpp) and refuse to write sheets if any row's
hash differs from the hash file by > 4 bits (images npy not row-aligned with the hashes); --force writes them anyway.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

import sheetlib as sl


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("pairs")
    ap.add_argument("images")
    ap.add_argument("N", type=int)
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "bands"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-band", type=int, default=24)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--px", type=int, default=96)
    ap.add_argument("--bands", default="0-4,6-12,14-20,22-28,30-36,38-44,46-52,54-64")
    ap.add_argument("--hashes", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    rec = sl.load_pairs(a.pairs, a.N)
    X = sl.open_images(a.images, a.N)
    sl.ensure_dir(a.outdir)
    px, gap, pad, cap_h, title_h = a.px, 4, 10, 22, 34
    cell_w, cell_h = 2 * px + gap, px + cap_h
    f_cap, f_title = sl.font(13), sl.font(16)
    rng = np.random.default_rng(a.seed)
    todo = []
    for band in a.bands.split(","):
        lo, hi = (int(x) for x in band.split("-"))
        idx = np.flatnonzero((rec["d"] >= lo) & (rec["d"] <= hi))
        k = min(a.per_band, len(idx))
        pick = rng.choice(idx, size=k, replace=False) if k else idx
        sel = rec[pick]
        todo.append((lo, hi, idx, k, sel[np.lexsort((sel["i"], sel["d"]))]))
    if a.hashes:
        h = sl.load_hashes(a.hashes, a.N)
        rows = np.unique(np.concatenate([np.concatenate([t[4]["i"], t[4]["j"]]) for t in todo]))
        bad = sl.check_rows(X, h, rows)
        print(f"hash check: {len(rows)} displayed rows re-hashed, {len(bad)} mismatch (> 4 bits)")
        if bad:
            print("  e.g.", bad[:10], f"(first bad row {min(b[0] for b in bad)})")
            if not a.force:
                raise SystemExit("images npy is not row-aligned with the hash file; not writing sheets (use --force)")
    for lo, hi, idx, k, sel in todo:
        rows = max(1, (k + a.cols - 1) // a.cols)
        W = pad + a.cols * (cell_w + pad)
        H = title_h + rows * (cell_h + pad) + pad
        im = Image.new("RGB", (W, H), "white")
        dr = ImageDraw.Draw(im)
        dr.text((pad, 8), f"Hamming band [{lo},{hi}]  -  {len(idx)} pairs in band (N={a.N}), {k} random shown (seed {a.seed})",
                fill="black", font=f_title)
        for c, r in enumerate(sel):
            x = pad + (c % a.cols) * (cell_w + pad)
            y = title_h + (c // a.cols) * (cell_h + pad)
            im.paste(sl.thumb(X, r["i"], px), (x, y))
            im.paste(sl.thumb(X, r["j"], px), (x + px + gap, y))
            dr.text((x, y + px + 3), f"d={int(r['d'])}  {int(r['i'])} / {int(r['j'])}", fill="black", font=f_cap)
        out = f"{a.outdir}/band_{lo:02d}_{hi:02d}.png"
        im.save(out)
        print(f"band [{lo},{hi}]: {len(idx)} pairs, {k} shown -> {out}")


if __name__ == "__main__":
    main()
