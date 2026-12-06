# Run: python3 bench/roofline.py   (needs numpy and matplotlib)
"""Roofline plot for the bitcore 1-bit tensor-core engine.

Reads results/engine.csv (measured on H100) and writes
results/roofline.png (150 dpi) and results/roofline.svg.
Every plotted point comes from a CSV row; ceilings are the measured /
spec values listed in CEILINGS below.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "results", "engine.csv")
OUT_PNG = os.path.join(ROOT, "results", "roofline.png")
OUT_SVG = os.path.join(ROOT, "results", "roofline.svg")

COMPUTE_ROOF = 7.69e15  # measured wgmma BGMMA register-loop peak, bit-MAC/s
CEILINGS = [  # (value, label) thinner dashed horizontals
    (5.34e15, "mma.sync peak 5.34e15"),
    (9.7e14, "INT8 tensor core peak 9.7e14"),
    (1.345e14, "CUDA-core popcount peak 1.345e14"),
]
HBM_BW = 3.01e12  # measured HBM read bandwidth, bytes/s

INK = "#222222"
MUTED = "#666666"
GRID = "#e6e6e6"
# sequential single-hue (blue) ramp, light -> dark, for K
K_COLORS = {256: "#9ecae1", 512: "#4a98c9", 1024: "#1764ab", 2048: "#08306b"}
MODE_MARKERS = {"none": "o", "top1": "^", "thresh": "s"}
MODE_LABELS = {
    "none": "none (GEMM only)",
    "top1": "top1 (fused epilogue)",
    "thresh": "thresh (fused epilogue)",
}


def load():
    rows = []
    with open(CSV, newline="") as f:
        for r in csv.DictReader(f):
            d = {k: r[k] for k in ("mode",)}
            for k in ("M", "N", "K", "W", "LG", "sorted"):
                d[k] = int(r[k])
            for k in ("ms", "pairs_per_s", "bit_mac_per_s", "tma_GB_per_s"):
                d[k] = float(r[k])
            d["I"] = d["bit_mac_per_s"] / (d["tma_GB_per_s"] * 1e9)
            d["P"] = d["bit_mac_per_s"]
            rows.append(d)
    return rows


def find(rows, **kw):
    hits = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    if not hits:
        raise SystemExit(f"no CSV row matches {kw}")
    return max(hits, key=lambda r: r["P"])


def main():
    rows = load()
    xs = np.array([r["I"] for r in rows])
    ys = np.array([r["P"] for r in rows])

    x_lo, x_hi = 10.0, 10 ** np.ceil(np.log10(xs.max() * 2))
    y_lo, y_hi = 5e13, 2e16

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    # memory roof y = BW * I, clipped at compute roof
    ridge = COMPUTE_ROOF / HBM_BW
    xm = np.array([x_lo, ridge])
    ax.plot(xm, HBM_BW * xm, color=INK, lw=2, zorder=2)
    ax.plot([ridge, x_hi], [COMPUTE_ROOF] * 2, color=INK, lw=2, zorder=2)

    ax.text(x_hi / 1.15, COMPUTE_ROOF * 1.08,
            "wgmma BGMMA peak 7.69e15 bit-MAC/s (measured)",
            ha="right", va="bottom", fontsize=8.5, color=INK)
    # label along the slanted roof
    lx = 60.0
    p0 = ax.transData.transform((lx, HBM_BW * lx))
    p1 = ax.transData.transform((lx * 10, HBM_BW * lx * 10))
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.text(lx, HBM_BW * lx * 1.25, "HBM read BW 3.01 TB/s (measured)",
            rotation=ang, rotation_mode="anchor", fontsize=8.5, color=INK,
            ha="left", va="bottom")

    for val, lab in CEILINGS:
        ax.axhline(val, color=MUTED, lw=0.9, ls="--", zorder=1)
        ax.text(x_hi / 1.15, val * 1.06, lab, ha="right", va="bottom",
                fontsize=7.5, color=MUTED)

    # measured points
    for r in rows:
        ax.scatter(r["I"], r["P"], marker=MODE_MARKERS[r["mode"]],
                   s=46, c=K_COLORS[r["K"]], edgecolors="white",
                   linewidths=0.8, zorder=4)

    # annotations (each tied to an actual CSV row)
    notes = [
        (find(rows, mode="none", M=64, N=100_000_000),
         "M=64, N=1e8 scan", (-10, 28)),
        (find(rows, mode="top1", M=5632, N=100_000_000),
         "M=5632, N=1e8 top-1", (-150, -24)),
        (find(rows, mode="none", M=1_000_000, N=1_000_000, K=2048),
         "M=N=1e6 join (K=2048)", (-60, 30)),
        (find(rows, mode="top1", M=1_000_000, N=1_000_000, K=256),
         "M=N=1e6 join top-1 (K=256)", (8, -48)),
    ]
    for r, text, off in notes:
        ax.annotate(text, (r["I"], r["P"]), xytext=off,
                    textcoords="offset points", fontsize=7.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7,
                                    shrinkA=0, shrinkB=4),
                    zorder=5)

    ax.set_xlabel("operational intensity I  [bit-MAC per byte loaded (TMA)]",
                  color=INK)
    ax.set_ylabel("throughput  [bit-MAC/s]", color=INK)
    ax.set_title("bitcore roofline (H100, 1-bit tensor core, measured)",
                 fontsize=12, color=INK)
    ax.grid(True, which="major", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)

    mode_handles = [Line2D([], [], ls="", marker=MODE_MARKERS[m], color=MUTED,
                           markersize=7, label=MODE_LABELS[m])
                    for m in ("none", "top1", "thresh")]
    k_handles = [Line2D([], [], ls="", marker="o", color=K_COLORS[k],
                        markersize=7, label=f"K = {k}")
                 for k in sorted(K_COLORS)]
    leg1 = ax.legend(handles=mode_handles, title="mode", loc="upper left",
                     bbox_to_anchor=(0.16, 1.0), fontsize=8, title_fontsize=8,
                     frameon=False)
    ax.add_artist(leg1)
    ax.legend(handles=k_handles, title="K (bits)", loc="upper left",
              bbox_to_anchor=(0.0, 1.0), fontsize=8, title_fontsize=8,
              frameon=False)

    fig.text(0.01, 0.01,
             f"Points: {len(rows)} measured runs from results/engine.csv. "
             "I uses TMA global->shared bytes, which include L2-cache hits on the "
             "small query set,\nso effective bandwidth can exceed HBM (points "
             "above the HBM roof).",
             fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT_PNG, dpi=150)
    fig.savefig(OUT_SVG)
    print(f"wrote {OUT_PNG} and {OUT_SVG} ({len(rows)} points)")


if __name__ == "__main__":
    main()
