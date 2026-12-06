#!/usr/bin/env python3
"""Figure: QPS vs recall@10, bitcore (binary exact top-k' + float rerank, 1 H100) vs HNSW (CPU).
usage: python3 apps/retrieval/plot_qps_recall.py  -> results/retrieval_qps_recall.png/.svg
Reads results/retrieval_bitcore.csv and results/retrieval_hnsw.csv. One panel per library size (shared log y axis)."""
import csv, collections, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SER = [  # (label, color, marker, csv file, row filter)
    ("bitcore: exact binary top-k′ + float rerank (1× H100, batch 10k)", "#257de0", "o", "retrieval_bitcore.csv", lambda r: r["method"] == "bitcore_binary+float_rerank" and r["batch"] == "10000"),
    ("FAISS HNSW (M=32, 104 CPU threads, batch 10k)", "#f47230", "s", "retrieval_hnsw.csv", lambda r: r["method"] == "faiss_IndexHNSWFlat" and r["threads"] == "104" and r["batch"] == "10000"),
    ("hnswlib (M=32, 104 CPU threads, batch 10k)", "#00b894", "^", "retrieval_hnsw.csv", lambda r: r["method"] == "hnswlib" and r["threads"] == "104" and r["batch"] == "10000"),
]
data = collections.defaultdict(lambda: collections.defaultdict(list)); best = {}
for label, col, mk, fn, flt in SER:
    p = os.path.join(R, fn)
    if not os.path.exists(p): continue
    for r in csv.DictReader(open(p)):
        if flt(r): best[(int(r["N"]), label, r["params"])] = max(best.get((int(r["N"]), label, r["params"]), (0, 0)), (float(r["qps"]), float(r["recall_at_10"])))
for (N_, label, _), (qps, rec) in best.items(): data[N_][label].append((rec, qps))  # repeated measurements of one config: keep the fastest
Ns = sorted(data)
fig, axes = plt.subplots(1, len(Ns), figsize=(6.2 * len(Ns), 4.8), sharey=True, squeeze=False)
for ax, N in zip(axes[0], Ns):
    for label, col, mk, fn, flt in SER:
        pts = sorted(data[N].get(label, []))
        if not pts: continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=6, lw=2, mec="white", mew=1, label=label)
    ax.set_yscale("log"); ax.set_xlim(0.5, 1.003); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_title(f"N = {N:,} vectors (1024-d float → 1024 bit)", fontsize=11, color=INK, loc="left")
    ax.set_xlabel("recall@10 (vs exact float inner-product neighbours)", color=INK2, fontsize=9)
axes[0][0].set_ylabel("queries per second, end to end incl. rerank (log)", color=INK2, fontsize=9)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=1, frameon=False, fontsize=9, labelcolor=INK)
fig.suptitle("Binary exhaustive search on the 1-bit tensor core vs HNSW graph index\nCohere embed-english-v3 on MS MARCO v2.1", fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.13, 1, 0.97))
for ext in ("png", "svg"): fig.savefig(os.path.join(R, "retrieval_qps_recall." + ext), dpi=150, facecolor="white")
print("wrote", os.path.join(R, "retrieval_qps_recall.png"), "panels:", Ns)
