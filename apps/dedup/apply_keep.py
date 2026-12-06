#!/usr/bin/env python3
"""usage: apply_keep.py <images.npy> <keep.npy> <out.npy> [--urls urls.txt]

Writes the rows of <images.npy> whose entry in <keep.npy> (bool[N], from cluster.py) is True to <out.npy>, in the
original order, copying in chunks so the full array never has to fit in memory. Rows >= len(keep) are dropped.
With --urls, the row-aligned URL list is filtered the same way and written next to <out.npy> as <out>_urls.txt.
Used to build the de-duplicated mosaic base images (base32_full.npy -> base32_clean.npy).
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("images")
    ap.add_argument("keep")
    ap.add_argument("out")
    ap.add_argument("--urls", default=None)
    ap.add_argument("--chunk", type=int, default=1 << 20)
    a = ap.parse_args()
    X = np.load(a.images, mmap_mode="r")
    keep = np.load(a.keep)
    if keep.dtype != bool or len(keep) > len(X):
        raise SystemExit(f"{a.keep}: expected bool[N] with N <= {len(X)}")
    n_out = int(keep.sum())
    Y = np.lib.format.open_memmap(a.out + ".tmp", mode="w+", dtype=X.dtype, shape=(n_out,) + X.shape[1:])
    o = 0
    for s in range(0, len(keep), a.chunk):
        k = keep[s:s + a.chunk]
        part = np.asarray(X[s:s + len(k)])[k]
        Y[o:o + len(part)] = part
        o += len(part)
    assert o == n_out
    Y.flush()
    del Y
    os.replace(a.out + ".tmp", a.out)
    print(f"before {len(keep)} after {n_out} -> {a.out}")
    if a.urls:
        uo = (a.out[:-4] if a.out.endswith(".npy") else a.out) + "_urls.txt"
        with open(a.urls) as f, open(uo, "w") as g:
            for i, line in enumerate(f):
                if i >= len(keep):
                    break
                if keep[i]:
                    g.write(line)
        print("wrote", uo)


if __name__ == "__main__":
    main()
