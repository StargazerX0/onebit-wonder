#!/usr/bin/env python3
"""Place-recognition quality of the GPU matcher output (orb_reloc out=...tsv), same metrics as the CPU baselines.
usage: eval_gpu.py <seq> <result.tsv> [score=votes|margin]   -> prints recall@1, max recall at 100% precision, AP (4 m / 10 m)"""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import Seq, quality_fields
seq, fn = sys.argv[1], sys.argv[2]; mode = sys.argv[3] if len(sys.argv) > 3 else "votes"
s = Seq(seq, load_desc=False); t = np.loadtxt(fn, skiprows=1).reshape(-1, 6)
assert (t[:, 0].astype(int) == s.qframes).all()
best = t[:, 1].astype(int); score = t[:, 2] if mode == "votes" else t[:, 2] - t[:, 3]
best = np.where(t[:, 2] > 0, best, -1)
print(seq, mode, quality_fields(best, score, s))
