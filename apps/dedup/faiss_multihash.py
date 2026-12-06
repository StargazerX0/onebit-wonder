#!/usr/bin/env python3
"""usage: faiss_multihash.py <hashes.bin> <N> <T> <L> <b> <threads> <truth_pairs.bin> [--seed 1] [--no-permute] [--csv out.csv]

Third-party LSH-style baseline: FAISS IndexBinaryMultiHash(d=256, nhash=L, b) self range-search.
FAISS hashes table l on the CONSECUTIVE bits [l*b, (l+1)*b) of the code, so L*b <= 256 is required. Because pHash
bits are ordered by DCT frequency, consecutive bit blocks are very unequal in quality; by default all codes are
therefore passed through one fixed random bit permutation (seed) first, which turns the L tables into disjoint
random b-bit samples (closest to lsh_baseline.cpp; --no-permute = raw FAISS behaviour).
All N codes are added, then all N are queried with range_search(radius=T+1) (FAISS keeps d < radius); results are
reduced to unique pairs i<j with d <= T. seconds = add (bucketing) + range_search (candidate verification) + pair
extraction. candidates = FAISS's own counter of distance computations (indexBinaryHash_stats.ndis; every pair
is seen from both ends, candidates are deduplicated per query across tables).
Prints the same CSV line as lsh_baseline ("CSV,N,T,L,b,threads,seconds,candidates,found,truth,recall");
--csv appends it to a file (header written if new).
"""
import argparse
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    for k, t in (("hashes", str), ("N", int), ("T", int), ("L", int), ("b", int), ("threads", int), ("truth", str)):
        ap.add_argument(k, type=t)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-permute", action="store_true")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    import faiss
    if a.L * a.b > 256:
        raise SystemExit("FAISS IndexBinaryMultiHash needs L*b <= 256")
    faiss.omp_set_num_threads(a.threads)
    h = np.fromfile(a.hashes, dtype=np.uint8, count=a.N * 32).reshape(a.N, 32)
    if not a.no_permute:
        perm = np.random.default_rng(a.seed).permutation(256)
        h = np.packbits(np.unpackbits(h, axis=1, bitorder="little")[:, perm], axis=1, bitorder="little")
    h = np.ascontiguousarray(h)
    rec = np.fromfile(a.truth, dtype=np.dtype([("i", "<u4"), ("j", "<u4"), ("d", "<i4")]))
    rec = rec[(rec["d"] <= a.T) & (rec["j"] < a.N)]
    truth = np.unique(rec["i"].astype(np.uint64) << np.uint64(32) | rec["j"].astype(np.uint64))

    t0 = time.time()
    idx = faiss.IndexBinaryMultiHash(256, a.L, a.b)
    idx.add(h)
    t1 = time.time()
    st = faiss.cvar.indexBinaryHash_stats
    st.reset()
    lims, D, I = idx.range_search(h, a.T + 1)
    t2 = time.time()
    q = np.repeat(np.arange(a.N, dtype=np.int64), np.diff(lims).astype(np.int64))
    m = (I > q) & (D <= a.T)
    found = np.unique(q[m].astype(np.uint64) << np.uint64(32) | I[m].astype(np.uint64))
    secs = time.time() - t0
    cand = int(st.ndis)
    inter = np.intersect1d(found, truth, assume_unique=True)
    recall = len(inter) / len(truth) if len(truth) else 1.0
    print(f"faiss IndexBinaryMultiHash N={a.N} T={a.T} L={a.L} b={a.b} threads={a.threads} permute={not a.no_permute}")
    print(f"seconds={secs:.3f} (add {t1 - t0:.3f}, range_search {t2 - t1:.3f})  candidates(ndis)={cand}")
    print(f"found={len(found)} truth={len(truth)} found_in_truth={len(inter)} found_not_in_truth={len(found) - len(inter)} recall={recall:.4f}")
    line = f"{a.N},{a.T},{a.L},{a.b},{a.threads},{secs:.3f},{cand},{len(inter)},{len(truth)},{recall:.4f}"
    print("CSV," + line)
    if a.csv:
        new = not os.path.exists(a.csv)
        with open(a.csv, "a") as f:
            if new:
                f.write("N,T,L,b,threads,seconds,candidates,found,truth,recall\n")
            f.write(line + "\n")


if __name__ == "__main__":
    main()
