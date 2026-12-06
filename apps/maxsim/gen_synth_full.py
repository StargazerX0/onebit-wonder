#!/usr/bin/env python3
"""Synthetic variable-length encoding directory for maxsim2 (no download, no model).
usage: gen_synth_full.py <out_dir> [n_docs=200000] [n_queries=1000] [seed=1]
Writes doc_ntok.u8, doc_bits.bin (16 bytes per token, 128 sign bits LSB-first), q_bits.bin (32 x 16 bytes per query),
and unit-norm float16 token vectors doc_emb.f16 / q_emb.f16 whose signs are those bits (for the float re-rank).
Documents have 3..180 random tokens; each query is 32 noisy copies of tokens of one document."""
import os, sys
import numpy as np

out = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
Q = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
os.makedirs(out, exist_ok=True)

ntok = rng.integers(3, 181, size=N).astype(np.uint8)
off = np.concatenate([[0], np.cumsum(ntok.astype(np.int64))])
T = int(off[-1])
ntok.tofile(os.path.join(out, "doc_ntok.u8"))
off.astype(np.int64).tofile(os.path.join(out, "doc_off.i64"))


def unit_f16(n):  # n x 128 unit-norm vectors, no zeros (sign must be well defined after the fp16 cast)
    v = rng.standard_normal((n, 128), dtype=np.float32)
    v[np.abs(v) < 1e-2] = 1e-2
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)


def bits(v):      # bit j = (v[j] > 0), LSB-first
    return np.packbits(v > 0, axis=-1, bitorder="little")


with open(os.path.join(out, "doc_emb.f16"), "wb") as fe, open(os.path.join(out, "doc_bits.bin"), "wb") as fb:
    for s in range(0, T, 1 << 20):
        v = unit_f16(min(1 << 20, T - s)); v.tofile(fe); bits(v).tofile(fb)

emb = np.memmap(os.path.join(out, "doc_emb.f16"), np.float16, "r").reshape(T, 128)
q = np.empty((Q, 32, 128), np.float16)
for i, d in enumerate(rng.integers(0, N, size=Q)):
    t = np.sort(off[d] + rng.integers(0, ntok[d], size=32))
    v = emb[t].astype(np.float32) + 0.05 * rng.standard_normal((32, 128), dtype=np.float32)
    v[np.abs(v) < 1e-2] = 1e-2
    q[i] = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)
q.tofile(os.path.join(out, "q_emb.f16"))
bits(q).tofile(os.path.join(out, "q_bits.bin"))
print(f"wrote {out}: {N} docs, {T} tokens (mean {T / N:.1f}/doc), {Q} queries")
