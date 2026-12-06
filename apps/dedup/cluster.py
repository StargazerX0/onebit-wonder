#!/usr/bin/env python3
"""usage: cluster.py <pairs.bin> <N> <T> <out_prefix>

Duplicate groups from an exact pair list.
  pairs.bin : 12-byte records {uint32 i, uint32 j, int32 hamming} (e.g. the GPU engine's all-pairs output).
              Pairs with hamming <= T and both rows < N are used (others are ignored and counted).
Union-find (vectorised min-label propagation + pointer jumping, numpy) -> connected components of size >= 2.
Outputs
  <out_prefix>_groups.npy : int32[N]; -1 = singleton, otherwise the group id; groups are numbered 0,1,2,... in increasing
                            order of their smallest member (row id).
  <out_prefix>_keep.npy   : bool[N]; True for singletons and for the smallest row id of every group (gallery cleaning).
  <out_prefix>_stats.json : groups, images_in_groups, images_removed, pairs_used, size histogram, largest groups.
The stats are also printed.
"""
import json
import sys
import time

import numpy as np


def components(n, i, j):
    """Connected-component labels (label = smallest row id of the component) for edges (i, j)."""
    lab = np.arange(n, dtype=np.int64)
    if len(i) == 0:
        return lab
    i = i.astype(np.int64)
    j = j.astype(np.int64)
    while True:
        # hook: every edge pulls both endpoints' roots down to the smaller root
        li, lj = lab[i], lab[j]
        m = np.minimum(li, lj)
        changed = (li != m) | (lj != m)
        if not changed.any():
            break
        np.minimum.at(lab, li, m)
        np.minimum.at(lab, lj, m)
        # pointer jumping to full compression
        while True:
            nl = lab[lab]
            if np.array_equal(nl, lab):
                break
            lab = nl
    return lab


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(1)
    path, N, T, prefix = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    t0 = time.time()
    rec = np.fromfile(path, dtype=np.dtype([("i", "<u4"), ("j", "<u4"), ("d", "<i4")]))
    inN = (rec["i"] < N) & (rec["j"] < N)
    use = inN & (rec["d"] <= T)
    i, j = rec["i"][use], rec["j"][use]
    lab = components(N, i, j)
    size = np.bincount(lab, minlength=N)
    ingroup = size[lab] >= 2
    roots = np.flatnonzero((lab == np.arange(N)) & (size >= 2))  # sorted = by smallest member
    gid = np.full(N, -1, dtype=np.int64)
    gid[roots] = np.arange(len(roots))
    groups = np.where(ingroup, gid[lab], -1).astype(np.int32)
    keep = ~ingroup
    keep[roots] = True
    np.save(prefix + "_groups.npy", groups)
    np.save(prefix + "_keep.npy", keep)

    gsize = size[roots]
    hist = np.bincount(gsize)
    hist_d = {str(s): int(c) for s, c in enumerate(hist) if c and s >= 2}
    order = np.argsort(-gsize, kind="stable")[:20]
    stats = {
        "pairs_file": path, "N": N, "T": T,
        "pairs_in_file": int(len(rec)), "pairs_outside_N": int((~inN).sum()), "pairs_used": int(use.sum()),
        "groups": int(len(roots)), "images_in_groups": int(ingroup.sum()),
        "images_removed_by_keep": int(N - keep.sum()), "images_kept": int(keep.sum()),
        "max_group_size": int(gsize.max()) if len(gsize) else 0,
        "group_size_histogram": hist_d,
        "largest_groups": [{"group": int(g), "size": int(gsize[g]), "first_row": int(roots[g])} for g in order],
        "seconds": round(time.time() - t0, 2),
    }
    with open(prefix + "_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"N={N} T={T} pairs_used={stats['pairs_used']} (file {stats['pairs_in_file']}, outside N {stats['pairs_outside_N']})")
    print(f"groups={stats['groups']} images_in_groups={stats['images_in_groups']} "
          f"removed_by_keep={stats['images_removed_by_keep']} ({100.0 * stats['images_removed_by_keep'] / N:.3f}% of N)")
    print("group size histogram:", ", ".join(f"{k}:{v}" for k, v in hist_d.items()))
    print("largest groups:", ", ".join(f"g{d['group']}(size {d['size']}, row {d['first_row']})" for d in stats["largest_groups"][:10]))
    print(f"wrote {prefix}_groups.npy, {prefix}_keep.npy, {prefix}_stats.json  ({stats['seconds']} s)")


if __name__ == "__main__":
    main()
