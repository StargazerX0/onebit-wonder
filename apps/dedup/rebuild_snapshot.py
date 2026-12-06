#!/usr/bin/env python3
"""usage: rebuild_snapshot.py <data_dir> <N> <out.npy> [--chunks K]   (writes out.npy + out_urls.txt)

Re-creates an earlier base32_full.npy snapshot written by apps/mosaic/prepare_gallery.py (extend step) with
exactly N rows.
Why: write_snapshot() concatenates base32.npy + the *finished* extend chunks in chunk-index order, but chunks finish
out of order (64 in flight), so a later snapshot inserts previously missing chunks in the middle and rows after the
first gap MOVE. base32_full.npy is therefore NOT append-only, and row ids computed on an older snapshot (e.g. hashes
and pair lists made while the download was still running) no longer match the current file beyond the first gap.
The snapshot of size N is reconstructed as base32.npy + the first K chunks by file mtime (K found automatically as
the smallest K whose sizes sum to N - len(base)), concatenated in chunk-index order - the same rule as write_snapshot.
Always verify the result, e.g. by re-hashing it with phash and comparing with the hash file.
"""
import argparse
import glob
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("data_dir")
    ap.add_argument("N", type=int)
    ap.add_argument("out")
    ap.add_argument("--chunks", type=int, default=None)
    a = ap.parse_args()
    base = np.load(os.path.join(a.data_dir, "base32.npy"), mmap_mode="r")
    with open(os.path.join(a.data_dir, "base32_urls.txt")) as f:
        urls = [l for l in f.read().split("\n") if l]
    assert len(urls) == len(base)
    fs = sorted(glob.glob(os.path.join(a.data_dir, "chunks_full", "chunk_*.npz")), key=os.path.getmtime)
    need = a.N - len(base)
    sizes, tot, K = [], 0, None
    for k, p in enumerate(fs):
        with np.load(p) as z:
            tot += len(z["src"])
        if (a.chunks is None and tot == need) or (a.chunks is not None and k + 1 == a.chunks):
            K = k + 1
            break
    if K is None or tot != need:
        raise SystemExit(f"no prefix of chunks (by mtime) sums to {need} rows")
    parts = sorted(fs[:K], key=lambda p: int(p[-9:-4]))
    idx = [int(p[-9:-4]) for p in parts]
    print(f"{K} chunks, max index {max(idx)}, missing below max: {[k for k in range(max(idx)) if k not in set(idx)]}")
    X = np.lib.format.open_memmap(a.out + ".tmp", mode="w+", dtype=np.uint8, shape=(a.N, 32, 32, 3))
    X[: len(base)] = base
    o = len(base)
    for p in parts:
        with np.load(p) as z:
            x = z["x"]
            X[o:o + len(x)] = x
            o += len(x)
            urls.extend(z["src"].tolist())
    assert o == a.N == len(urls)
    X.flush()
    del X
    os.rename(a.out + ".tmp", a.out)
    uo = a.out[:-4] + "_urls.txt" if a.out.endswith(".npy") else a.out + "_urls.txt"
    with open(uo, "w") as f:
        f.write("\n".join(urls) + "\n")
    print(f"wrote {a.out} ({a.N} rows) and {uo}")


if __name__ == "__main__":
    main()
