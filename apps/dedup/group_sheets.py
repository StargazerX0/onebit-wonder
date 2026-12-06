#!/usr/bin/env python3
"""usage: group_sheets.py <groups.npy> <pairs.bin> <images.npy> <N> <T> <seed> [count=50] [outdir=<this dir>/samples]
                         [--per-sheet 10] [--max-members 8] [--px 96] [--hashes hashes.bin [--force]] [--urls urls.txt]

Unbiased visual audit of duplicate groups. Draws `count` group ids uniformly at random WITHOUT replacement
among all groups of <groups.npy> (output of cluster.py; numpy default_rng(seed)), no filtering / cherry-picking, and writes
  <outdir>/groups_T{T}_sampled.txt   sampled group ids in draw order (one per line, header comment)
  <outdir>/groups_T{T}_sheet{k}.png  k = 1.., --per-sheet groups per sheet (sorted by group id), one group per row:
                                     a label (group id, size, pairwise-distance range) + up to --max-members members
                                     (smallest row ids first; the first one is the member cluster.py keeps), each 32x32
                                     thumbnail upscaled to px x px (LANCZOS), captioned with its row id and its Hamming
                                     distance d to the first member.
  <outdir>/groups_T{T}_index.md      table: group id, size, sheet, min/max pairwise Hamming distance within the group
                                     as far as the pairs file knows (#known pairs / #possible), member rows (+ photo page
                                     URLs of the shown members with --urls).
Distance to the first member: exact when --hashes is given; otherwise taken from the pairs file, shown as ">P" when the
pair is not in the file (P = the largest distance in the file). With --hashes, every shown image is also re-hashed and the
sheets are refused if the images npy is not row-aligned with the hash file (see README; --force overrides).
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

import sheetlib as sl


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("groups")
    ap.add_argument("pairs")
    ap.add_argument("images")
    ap.add_argument("N", type=int)
    ap.add_argument("T", type=int)
    ap.add_argument("seed", type=int)
    ap.add_argument("count", type=int, nargs="?", default=50)
    ap.add_argument("outdir", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples"))
    ap.add_argument("--per-sheet", type=int, default=10)
    ap.add_argument("--max-members", type=int, default=8)
    ap.add_argument("--px", type=int, default=96)
    ap.add_argument("--hashes", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--urls", default=None)
    a = ap.parse_args()

    G = np.load(a.groups, mmap_mode="r")
    if len(G) < a.N:
        raise SystemExit(f"{a.groups} has {len(G)} rows < N")
    G = np.asarray(G[: a.N])
    rows_in = np.flatnonzero(G >= 0)
    order = np.argsort(G[rows_in], kind="stable")
    rows_sorted = rows_in[order]  # grouped, row ids ascending inside a group
    gids, starts, sizes = np.unique(G[rows_sorted], return_index=True, return_counts=True)
    ng = len(gids)
    if ng == 0:
        raise SystemExit("no groups")
    if gids[-1] != ng - 1:
        print("warning: group ids are not contiguous 0..G-1")
    rng = np.random.default_rng(a.seed)
    k = min(a.count, ng)
    drawn = rng.choice(ng, size=k, replace=False)  # positions into gids
    sl.ensure_dir(a.outdir)
    with open(os.path.join(a.outdir, f"groups_T{a.T}_sampled.txt"), "w") as f:
        f.write(f"# {k} of {ng} groups drawn uniformly without replacement, numpy default_rng({a.seed}); groups={a.groups} N={a.N} T={a.T}\n")
        f.write("\n".join(str(int(gids[p])) for p in drawn) + "\n")

    rec = sl.load_pairs(a.pairs, a.N)
    pmax = int(rec["d"].max()) if len(rec) else 0
    gi, gj = G[rec["i"]], G[rec["j"]]
    sel_set = set(int(gids[p]) for p in drawn)
    pd = {}
    for r in rec[(gi >= 0) & (gi == gj) & np.isin(gi, list(sel_set))]:
        pd[(int(r["i"]), int(r["j"]))] = int(r["d"])
    h = sl.load_hashes(a.hashes, a.N) if a.hashes else None
    X = sl.open_images(a.images, a.N)

    groups = []
    for p in sorted(drawn, key=lambda p: gids[p]):
        g, s = int(gids[p]), int(sizes[p])
        mem = rows_sorted[starts[p]: starts[p] + s]
        mset = set(int(m) for m in mem)
        ds = [d for (i, j), d in pd.items() if i in mset]
        shown = [int(m) for m in mem[: a.max_members]]
        first = shown[0]
        dfirst = []
        for m in shown:
            if h is not None:
                dfirst.append(str(sl.hamming(h, first, m)))
            elif m == first:
                dfirst.append("0")
            else:
                d = pd.get((first, m))
                dfirst.append(str(d) if d is not None else f">{pmax}")
        groups.append(dict(g=g, size=s, mem=[int(m) for m in mem], shown=shown, dfirst=dfirst,
                           dmin=min(ds) if ds else None, dmax=max(ds) if ds else None, known=len(ds)))

    if h is not None:
        allshown = [m for gr in groups for m in gr["shown"]]
        bad = sl.check_rows(X, h, allshown)
        print(f"hash check: {len(allshown)} shown rows re-hashed, {len(bad)} mismatch (> 4 bits)")
        if bad:
            print("  e.g.", bad[:10])
            if not a.force:
                raise SystemExit("images npy is not row-aligned with the hash file; not writing sheets (use --force)")
    urls = sl.read_url_lines(a.urls, [m for gr in groups for m in gr["shown"]]) if a.urls else {}

    px, pad, lab_w, cap_h, title_h = a.px, 8, 190, 36, 34
    f_cap, f_lab, f_title = sl.font(12), sl.font(14), sl.font(16)
    W = pad + lab_w + a.max_members * (px + pad)
    nsheet = (len(groups) + a.per_sheet - 1) // a.per_sheet
    md = [f"# Duplicate-group audit, T={a.T}", "",
          f"{k} of {ng} groups drawn uniformly at random without replacement (numpy default_rng({a.seed})), no filtering. "
          f"groups=`{a.groups}`, pairs=`{a.pairs}`, images=`{a.images}`, N={a.N}. "
          f"Pairwise distances are those present in the pairs file (it holds pairs with d <= {pmax}); "
          f"'known' = pairs present / possible pairs in the group. "
          f"Fill the 'verdict' column by eye (true dup / near-dup / false).", "",
          "| group | size | sheet | min d | max d | known pairs | shown rows (d to first) | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    for sidx in range(nsheet):
        chunk = groups[sidx * a.per_sheet: (sidx + 1) * a.per_sheet]
        H = title_h + len(chunk) * (px + cap_h + pad) + pad
        im = Image.new("RGB", (W, H), "white")
        dr = ImageDraw.Draw(im)
        name = f"groups_T{a.T}_sheet{sidx + 1}.png"
        dr.text((pad, 8), f"T={a.T}: random groups (seed {a.seed}), sheet {sidx + 1}/{nsheet}; d = Hamming distance to the first member",
                fill="black", font=f_title)
        for r, gr in enumerate(chunk):
            y = title_h + r * (px + cap_h + pad)
            dr.line([(pad, y - pad // 2), (W - pad, y - pad // 2)], fill=(200, 200, 200))
            rng_s = f"d {gr['dmin']}..{gr['dmax']}" if gr["known"] else "d ?"
            npos = gr["size"] * (gr["size"] - 1) // 2
            dr.text((pad, y + 4), f"group {gr['g']}", fill="black", font=f_lab)
            dr.text((pad, y + 24), f"size {gr['size']}" + (f" (shown {len(gr['shown'])})" if gr["size"] > len(gr["shown"]) else ""), fill="black", font=f_lab)
            dr.text((pad, y + 44), f"pairs {rng_s}", fill="black", font=f_lab)
            dr.text((pad, y + 64), f"known {gr['known']}/{npos} pairs", fill=(90, 90, 90), font=f_cap)
            for c, (m, d) in enumerate(zip(gr["shown"], gr["dfirst"])):
                x = pad + lab_w + c * (px + pad)
                im.paste(sl.thumb(X, m, px), (x, y))
                dr.text((x, y + px + 2), f"{m}", fill="black", font=f_cap)
                dr.text((x, y + px + 17), "first (kept)" if c == 0 else f"d={d}", fill="black", font=f_cap)
            shown_s = ", ".join(f"{m} ({d})" for m, d in zip(gr["shown"], gr["dfirst"]))
            if gr["size"] > len(gr["shown"]):
                shown_s += f", ... +{gr['size'] - len(gr['shown'])} more"
            md.append(f"| {gr['g']} | {gr['size']} | {name} | {gr['dmin']} | {gr['dmax']} | {gr['known']}/{npos} | {shown_s} | |")
        im.save(os.path.join(a.outdir, name))
        print("wrote", os.path.join(a.outdir, name))
    if urls:
        md += ["", "## Photo pages of the shown members", ""]
        for gr in groups:
            md.append(f"- group {gr['g']}: " + ", ".join(f"[{m}]({urls.get(m, '')})" for m in gr["shown"]))
    with open(os.path.join(a.outdir, f"groups_T{a.T}_index.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", os.path.join(a.outdir, f"groups_T{a.T}_index.md"), "and", os.path.join(a.outdir, f"groups_T{a.T}_sampled.txt"))


if __name__ == "__main__":
    main()
