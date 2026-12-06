#!/usr/bin/env python3
"""Recall of MinHash-LSH banding pipelines against the GPU engine's exact all-pairs list (text near-dup).
usage: recall_vs_exact.py <engine_pairs.bin> <sig1bit.bin> <N> <lsh_pairs.bin>...   (appends rows to results/textdedup_recall.csv, or to $RECALL_CSV if set)
engine pairs: (uint32 i, uint32 j, int32 hamming), all pairs with Hamming <= 102 on the 1024-bit 1-bit-MinHash signatures
              (estimated Jaccard = 1 - 2*H/1024 >= 0.80).
lsh pairs:    (uint32 i, uint32 j, float32 est_J) = pairs that collide in >= 1 band and have 1024-bin estimated J >= 0.8.
Degenerate documents (signature popcount outside [384, 640], i.e. almost-constant signatures from texts with a handful of
distinct shingles) are removed from both sides. Truth sets: engine pairs at H <= 102 (J>=0.80), H <= 77 (J>=0.85), H <= 51 (J>=0.90)."""
import sys, os, numpy as np
eng, sigf, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
sig = np.fromfile(sigf, dtype=np.uint8, count=N * 128).reshape(N, 128)
pop = np.unpackbits(sig, axis=1).sum(1) if N <= 2_000_000 else np.concatenate([np.unpackbits(sig[a:a + 500000], axis=1).sum(1) for a in range(0, N, 500000)])
ok = (pop >= 384) & (pop <= 640); print(f"N={N}, degenerate signatures removed: {int((~ok).sum())}")
e = np.fromfile(eng, dtype=np.int32).reshape(-1, 3); ei, ej, eh = e[:, 0].astype(np.int64), e[:, 1].astype(np.int64), e[:, 2]
m = (ei < N) & (ej < N); ei, ej, eh = ei[m], ej[m], eh[m]; m = ok[ei] & ok[ej]; print(f"engine pairs H<=102: {len(ei)} total, {int(m.sum())} after removing degenerate docs")
ei, ej, eh = ei[m], ej[m], eh[m]; ekey = np.minimum(ei, ej) * N + np.maximum(ei, ej)
out = os.environ.get("RECALL_CSV") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "textdedup_recall.csv"); new = not os.path.exists(out); f = open(out, "a")
if new: f.write("N,lsh_file,lsh_pairs,truth_J80,recall_J80,truth_J85,recall_J85,truth_J90,recall_J90,lsh_pairs_not_in_engine_list\n")
for fn in sys.argv[4:]:
    l = np.fromfile(fn, dtype=[("i", "<u4"), ("j", "<u4"), ("J", "<f4")]); li, lj = l["i"].astype(np.int64), l["j"].astype(np.int64)
    mm = ok[li] & ok[lj]; li, lj = li[mm], lj[mm]; lkey = np.unique(np.minimum(li, lj) * N + np.maximum(li, lj))
    row = [N, os.path.basename(fn), len(lkey)]
    for H in (102, 77, 51):
        t = ekey[eh <= H]; row += [len(t), round(float(np.isin(t, lkey, assume_unique=False).mean()), 4)]
    row.append(int((~np.isin(lkey, ekey)).sum())); print(row); f.write(",".join(map(str, row)) + "\n")
