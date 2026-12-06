#!/usr/bin/env python3
"""show_pair.py i j  -- print two documents (by signature row) and their exact 5-shingle Jaccard,
plus the signature-based estimates (1-bit Hamming and 32-bit equal-bin fraction).

Env: TEXTDEDUP_DATA (default $BITCORE_DATA/textdedup, BITCORE_DATA defaults to ./data).
Options: --chars N (default 600), --tag 10M
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textlib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("i", type=int)
    ap.add_argument("j", type=int)
    ap.add_argument("--chars", type=int, default=600)
    ap.add_argument("--tag", default="10M")
    a = ap.parse_args()
    d = textlib.DATA_DIR
    docs, idx = textlib.fetch_docs([a.i, a.j], os.path.join(d, f"doc_index_{a.tag}.tsv"))
    sh = {}
    for r in (a.i, a.j):
        shard, line, nw, url = idx[r]
        t = docs[r]["text"]
        sh[r] = textlib.shingles(t)
        print(f"=== row {r}  {shard}:{line}  n_words={nw}  url={url}")
        print(t[:a.chars] + ("..." if len(t) > a.chars else ""))
        print()
    J = textlib.jaccard(sh[a.i], sh[a.j])
    b = np.memmap(os.path.join(d, f"sig1bit_{a.tag}.bin"), dtype=np.uint8, mode="r").reshape(-1, 128)
    m = np.memmap(os.path.join(d, f"minhash_{a.tag}.u32"), dtype=np.uint32, mode="r").reshape(-1, 1024)
    ham = int(np.unpackbits(b[a.i] ^ b[a.j]).sum())
    eq = float((m[a.i] == m[a.j]).mean())
    print(f"exact 5-shingle Jaccard = {J:.4f}  (|A|={len(sh[a.i])}, |B|={len(sh[a.j])}, |A&B|={len(sh[a.i] & sh[a.j])})")
    print(f"1-bit: Hamming = {ham}/1024 -> J_est = 1 - 2*H/1024 = {1 - 2 * ham / 1024:.4f}")
    print(f"32-bit minhash: equal bins = {eq:.4f}")


if __name__ == "__main__":
    main()
