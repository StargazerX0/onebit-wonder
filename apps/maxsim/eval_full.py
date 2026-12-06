#!/usr/bin/env python3
"""Quality of maxsim2 result files on MS MARCO dev.small (row index == pid when the directory has no docids.txt).
usage: eval_full.py <enc_dir> <result_file> <K> [bin|rr]
  bin: maxsim2 out=   -> Q x K x (int32 row, int32 score)        (binary stage)
  rr : maxsim2 outrr= -> Q x K int32 rows, then Q x K float32    (after the float rerank)
prints MRR@10, Recall@50/100/1000 (recall = fraction of a query's relevant passages retrieved, averaged over queries)."""
import sys, os, numpy as np
d, fn, K = sys.argv[1], sys.argv[2], int(sys.argv[3]); kind = sys.argv[4] if len(sys.argv) > 4 else "bin"
qids = [l.strip() for l in open(os.path.join(d, "qids.txt")) if l.strip()]
docids = [l.strip() for l in open(os.path.join(d, "docids.txt"))] if os.path.exists(os.path.join(d, "docids.txt")) else None
rel = {}
for l in open(os.path.join(d, "qrels.tsv")):
    p = l.split()
    if len(p) >= 3 and int(p[-1]) > 0: rel.setdefault(p[0], set()).add(p[1] if len(p) == 3 else p[2])
raw = np.fromfile(fn, dtype=np.int32)
Q = raw.size // (2 * K); rows = raw[:Q * K * 2].reshape(Q, K, 2)[:, :, 0] if kind == "bin" else raw[:Q * K].reshape(Q, K)
mrr = 0.0; rec = {50: 0.0, 100: 0.0, 1000: 0.0}; n = 0
for q in range(Q):
    r = rel.get(qids[q]);
    if not r: continue
    n += 1; ids = [(docids[x] if docids else str(x)) if x >= 0 else None for x in rows[q]]
    for i, x in enumerate(ids[:10]):
        if x in r: mrr += 1.0 / (i + 1); break
    for c in rec:
        if c <= K: rec[c] += len(r.intersection(ids[:c])) / len(r)
print(f"{fn}: queries={n} MRR@10={mrr / n:.4f} " + " ".join(f"R@{c}={rec[c] / n:.4f}" for c in rec if c <= K))
