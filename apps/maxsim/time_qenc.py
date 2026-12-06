#!/usr/bin/env python3
"""Time ColBERTv2 query encoding (tokenise + BERT + linear + normalise + sign bits) on one GPU.
Reported separately from search. usage: time_qenc.py <enc_dir> <queries.tsv>"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colbert_enc import ColBERTEncoder, pack_codes
from encode_full import MODEL
enc_dir, qfile = sys.argv[1], sys.argv[2]
texts = [l.rstrip("\n").split("\t", 1)[1] for l in open(qfile)]
enc = ColBERTEncoder(MODEL, "cuda", doc_maxlen=180)
def run(tx, bs):
    out = []
    for i in range(0, len(tx), bs):
        Q = enc.encode_queries(tx[i:i + bs]); out.append(pack_codes(Q)[..., :16])
    torch.cuda.synchronize(); return torch.cat(out)
run(texts[:256], 64); run(texts[:16], 1)                      # warm-up
ref = np.fromfile(f"{enc_dir}/q_bits.bin", dtype=np.uint8)
for bs, n in ((len(texts), len(texts)), (64, len(texts)), (8, 1024), (1, 1024)):
    torch.cuda.synchronize(); t = time.time(); bits = run(texts[:n], bs); dt = time.time() - t
    same = np.array_equal(bits.cpu().numpy().ravel(), ref[:bits.numel()])
    print(f"batch {bs:5d}: {n} queries in {dt*1e3:8.1f} ms  = {dt/n*1e3:6.3f} ms/query, {dt/((n+bs-1)//bs)*1e3:7.2f} ms/batch, "
          f"{n/dt:8.0f} queries/s  bits identical to q_bits.bin: {same}")
