#!/usr/bin/env python3
"""Estimator sanity check (catches densification / packing bugs).

usage: estimator_check.py CAND_PAIRS.bin N_PREFIX [--sample 40000] [--per-bin 150] [--bands-cols 128] [--out tsv]

CAND_PAIRS.bin: records (uint32 i, uint32 j, float32) from minhash_lsh (candidate mode, out=...), i.e. pairs
drawn from LSH-bucket collisions. We sample uniformly from the candidates, compute the EXACT 5-shingle
Jaccard from the texts, then stratify by exact J into 0.05-wide bins over [0.3, 1.0] and keep up to
--per-bin pairs per bin (stratifying on the exact value avoids selection bias on the estimators).
Estimators compared:
  J1  = 1 - 2*Hamming/1024           (1-bit signatures, sig1bit_10M.bin)
  Jm  = fraction of equal bins        (32-bit minhash_10M.u32)
Both are also computed on bins [bands-cols, 1024) only, i.e. excluding the bins used for banding (the
candidate selection conditions on those bins agreeing in >= 1 band, which biases them upward slightly).
"""
import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textlib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("nprefix", type=int)
    ap.add_argument("--sample", type=int, default=40000)
    ap.add_argument("--per-bin", type=int, default=150)
    ap.add_argument("--bands-cols", type=int, default=128)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = textlib.DATA_DIR
    rec = np.fromfile(a.pairs, dtype=np.dtype([("i", "<u4"), ("j", "<u4"), ("e", "<f4")]))
    rec = rec[(rec["i"] < a.nprefix) & (rec["j"] < a.nprefix)]
    rng = random.Random(a.seed)
    idx = rng.sample(range(len(rec)), min(a.sample, len(rec)))
    P = [(int(rec["i"][k]), int(rec["j"][k])) for k in idx]
    rows = sorted({r for p in P for r in p})
    print(f"{len(rec)} candidate pairs, sampled {len(P)}, fetching {len(rows)} docs...", flush=True)
    docs, _ = textlib.fetch_docs(rows, os.path.join(d, "doc_index_10M.tsv"))
    sh = {r: textlib.shingles(docs[r]["text"]) for r in rows}
    exact = np.array([textlib.jaccard(sh[i], sh[j]) for i, j in P])
    # stratify by exact J
    edges = np.round(np.arange(0.30, 1.0001, 0.05), 2)
    chosen = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        last = hi >= 1.0
        sel = [k for k in range(len(P)) if exact[k] >= lo and (exact[k] < hi or (last and exact[k] <= 1.0))]
        rng.shuffle(sel)
        chosen += sel[:a.per_bin]
    chosen = np.array(sorted(chosen))
    I = np.array([P[k][0] for k in chosen]); Jr = np.array([P[k][1] for k in chosen]); E = exact[chosen]
    b = np.memmap(os.path.join(d, "sig1bit_10M.bin"), dtype=np.uint8, mode="r").reshape(-1, 128)
    m = np.memmap(os.path.join(d, "minhash_10M.u32"), dtype=np.uint32, mode="r").reshape(-1, 1024)
    xb = np.unpackbits(b[I] ^ b[Jr], axis=1, bitorder="little")          # bit k = bin k
    eqm = (m[I] == m[Jr])
    c0 = a.bands_cols
    est = {
        "J1_all1024": 1 - 2 * xb.mean(1),
        "Jm_all1024": eqm.mean(1),
        f"J1_bins{c0}-1023": 1 - 2 * xb[:, c0:].mean(1),
        f"Jm_bins{c0}-1023": eqm[:, c0:].mean(1),
    }
    # cross-check packing: bit k must equal the low bit of the 32-bit value of bin k
    lowbit = (m[I] & 1).astype(np.uint8)
    unpacked = np.unpackbits(b[I], axis=1, bitorder="little")
    pack_ok = bool((lowbit == unpacked).all())
    print(f"packing check (sig1bit bit k == minhash_u32[k] & 1, LSB-first): {'OK' if pack_ok else 'MISMATCH'}")
    print(f"pairs in check: {len(E)}; exact J range {E.min():.3f}..{E.max():.3f}")
    hdr = f"{'J bin':>11} {'n':>4} " + " ".join(f"{k + ' bias':>22} {'rmse':>6}" for k in est)
    print(hdr)
    lines = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (E >= lo) & ((E < hi) if hi < 1.0 else (E <= 1.0))
        if not s.any():
            continue
        row = f"[{lo:.2f},{hi:.2f}) {s.sum():4d} " + " ".join(
            f"{(v[s] - E[s]).mean():+22.4f} {np.sqrt(((v[s] - E[s]) ** 2).mean()):6.4f}" for v in est.values())
        print(row)
        lines.append(row)
    print(f"{'ALL':>11} {len(E):4d} " + " ".join(
        f"{(v - E).mean():+22.4f} {np.sqrt(((v - E) ** 2).mean()):6.4f}" for v in est.values()))
    # theory: independent-hash variances (OPH+densification is close to but not exactly this)
    th1 = np.sqrt(((1 - E ** 2) / 1024).mean()); thm = np.sqrt((E * (1 - E) / 1024).mean())
    print(f"theoretical RMSE (independent hashes, K=1024): 1-bit {th1:.4f}, 32-bit {thm:.4f}")
    if a.out:
        with open(a.out, "w") as f:
            f.write("i\tj\texact_J\t" + "\t".join(est) + "\n")
            for k in range(len(E)):
                f.write(f"{I[k]}\t{Jr[k]}\t{E[k]:.5f}\t" + "\t".join(f"{v[k]:.5f}" for v in est.values()) + "\n")


if __name__ == "__main__":
    main()
