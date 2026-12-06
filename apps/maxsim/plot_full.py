#!/usr/bin/env python3
"""Throughput vs quality on the full MS MARCO passage collection (8.84M passages, dev.small).
Reads results/maxsim_full_bitcore.csv, results/maxsim_full_bitcore_quality.txt, results/maxsim_full_baselines.csv.
Every point is measured on this machine except the hollow grey ones (published, other hardware)."""
import csv, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = dict(b6="#257de0", b1="#f47230", plaid="#00b894", flt="#f2a600", cpu="#ee7fac", pub="#8a8a8a")
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"

qual = {}
for l in open("results/maxsim_full_bitcore_quality.txt"):
    kp = int(re.match(r"kp(\d+)_", l).group(1))
    qual[kp] = {k: float(v) for k, v in re.findall(r"(MRR@10|R@100)=([\d.]+)", l)}
eng = {}   # (gpus, batch, kprime) -> qps
for r in csv.DictReader(open("results/maxsim_full_bitcore.csv")):
    if r["fixed"] == "1": continue
    eng[(int(r["gpus"]), int(r["batch"]), int(r["kprime"]))] = float(r["qps"])
base = list(csv.DictReader(open("results/maxsim_full_baselines.csv")))
def num(x): return float(x) if x not in ("", None) else None
BIN = dict(mrr=0.3803, r100=0.9026)          # binary exhaustive, no rerank (torch reference; engine output identical)

plaid, pub = [], []
for r in base:
    m, p = r["method"], r["params"]
    if m == "PLAID colbert-ai 0.2.22" and "search_all" not in p and r["n_queries"] == "6980":
        plaid.append((p, num(r["MRR@10"]), num(r["R@100"]), float(r["qps"])))
    if r["status"] == "published" and m.startswith("PLAID"):
        pub.append((m, num(r["MRR@10"]), num(r["R@100"]), float(r["qps"])))
# keep one row per PLAID configuration (prefer the isolated re-run)
cfg = {}
for p, a, b, q in plaid:
    key = p.replace(";run=isolated", "")
    if key not in cfg or "isolated" in p: cfg[key] = (a, b, q)
flt = next(r for r in base if r["method"] == "float_exhaustive_maxsim" and "triton" in r["params"])
cpu = next(r for r in base if r["method"].startswith("cpu_binary") and "all physical cores" in r["params"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(1, 2, figsize=(13.2, 6.3), sharey=True)
KPS = [10, 20, 50, 100, 200, 500, 1000]
for ax, key, xl in ((axs[0], "MRR@10", "MRR@10"), (axs[1], "R@100", "Recall@100")):
    qk = "mrr" if key == "MRR@10" else "r100"
    for g, col, name in ((6, C["b6"], "6× H100"), (1, C["b1"], "1× H100")):
        pts = [(qual[k][key], eng[(g, 6980, k)], k) for k in KPS if key in qual[k]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, lw=2, ms=6.5, mec="white", mew=1.2, zorder=4)
        ax.plot([BIN[qk]], [eng[(g, 6980, 0)]], "s", color=col, ms=7.5, mec="white", mew=1.2, zorder=4)
        ax.plot([BIN[qk], pts[0][0]], [eng[(g, 6980, 0)], pts[0][1]], ":", color=col, lw=1.3, zorder=3)
        for x, y, k in pts:
            if g == 1 and k in (200, 500): continue
            if ax is axs[0] and k == 50: continue
            left = (ax is axs[0] and k <= 20) or (ax is axs[1] and k == 100)
            ax.annotate(f"k′={k}", (x, y), textcoords="offset points", xytext=(-4, 8) if left else (8, -3),
                        ha="right" if left else "left", fontsize=8, color=INK2)
    # one query at a time, 1 GPU
    sq = [(qual[k][key], eng[(1, 1, k)], k) for k in (10, 100, 1000) if (1, 1, k) in eng and key in qual[k]]
    ax.plot([p[0] for p in sq], [p[1] for p in sq], "--D", color=C["b1"], lw=1.3, ms=6.5, mfc="white", mew=1.8, zorder=4)
    for x, y, k in sq:
        ax.annotate(f"k′={k}", (x, y), textcoords="offset points", xytext=(8, -3) if (k > 10 and ax is axs[0]) or k == 1000 else (-8, -16),
                    ha="left" if (k > 10 and ax is axs[0]) or k == 1000 else "right", fontsize=8, color=INK2)
    px = [(v[0] if key == "MRR@10" else v[1], v[2]) for v in cfg.values()]
    px = [p for p in px if p[0] is not None and (key == "MRR@10" or p[0] > 0.85)]
    ax.plot([p[0] for p in px], [p[1] for p in px], "^", color=C["plaid"], ms=8, mec="white", mew=1.1, zorder=5)
    ax.plot([num(flt[key])], [float(flt["qps"])], "P", color=C["flt"], ms=10, mec="white", mew=1.1, zorder=5)
    ax.plot([BIN[qk]], [float(cpu["qps"])], "X", color=C["cpu"], ms=10, mec="white", mew=1.1, zorder=5)
    for m, a, b, q in pub:
        x = a if key == "MRR@10" else b
        if x is not None: ax.plot([x], [q], "^", mfc="white", mec=C["pub"], mew=1.6, ms=8, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(10, 5000); ax.set_xlabel(f"{xl}  (MS MARCO dev.small, 6,980 queries)")
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.grid(True, which="minor", axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_yticks([10, 30, 100, 300, 1000, 3000]); ax.set_yticklabels(["10", "30", "100", "300", "1,000", "3,000"])
axs[0].set_ylabel("queries per second (search only; query encoding excluded)")
axs[0].set_xlim(0.3790, 0.4024); axs[1].set_xlim(0.8985, 0.9205)

a = axs[0]; t = dict(fontsize=9, fontweight="bold")
a.text(0.3808, 3550, "this engine, 6× H100, all queries in one batch", color=C["b6"], **t)
a.text(0.3808, 630, "this engine, 1× H100, all queries in one batch", color=C["b1"], **t)
a.text(0.3806, 2550, "binary only,\nno rerank", color=INK2, fontsize=8, va="top")
a.text(0.3945, 188, "this engine, 1× H100, one query at a time", color=C["b1"], ha="right", va="bottom", **t)
a.text(0.3920, 50, "PLAID (colbert-ai 0.2.22), 1× H100,\none query at a time; k = 10 / 100 / 1000,\nncells 1–8", color="#00795f", ha="right", va="center", **t)
a.text(0.4020, 23.5, "FP16 float exhaustive (Triton), 1× H100", color="#9a6a00", ha="right", va="top", **t)
a.text(0.3808, 15.3, "CPU AVX-512 Hamming MaxSim,\n104 cores, binary only", color="#b83b74", ha="left", va="top", **t)
a.text(0.3936, 87, "published PLAID, 1× TITAN V (hollow)", color=INK2, ha="right", va="center", fontsize=8)
axs[1].text(0.8990, 240, "not shown: PLAID k=100, ncells=1 is off scale\nto the left (R@100 0.825, 126 q/s)", color="#00795f", fontsize=8, va="center")
fig.suptitle("Exhaustive binary ColBERT on H100 1-bit tensor cores vs PLAID — full MS MARCO passages (8,841,823 docs, 597M tokens)",
             x=0.012, ha="left", fontsize=12, fontweight="bold")
fig.text(0.012, 0.925, "Filled points: measured on the same machine (H100 80GB SXM, 2× Xeon 8481C). Engine = binary exhaustive top-k′ on the tensor cores, then float MaxSim rerank of the k′ candidates\n"
         "(ColBERTv2 checkpoint, no index). Batched and one-at-a-time are different operating regimes: colbert-ai searches one query at a time, so compare PLAID with the dashed line.", fontsize=8.6, color=INK2, va="top")
fig.tight_layout(rect=(0, 0, 1, 0.88))
for ext in ("png", "svg"): fig.savefig(f"results/maxsim_full_qps_mrr.{ext}", dpi=170)
print("wrote results/maxsim_full_qps_mrr.png/.svg")
