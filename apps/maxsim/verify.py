#!/usr/bin/env python3
"""Independent CPU (numpy) checks of the encoded files and of ref_binary_top1000.bin.

  python verify.py --enc DIR [--nq 20] [--ndocs 20000]
Checks: [b,~b] layout + all-zero padding slots; sign bits == emb > 0; query codes; and, for the first nq
queries, binary scores recomputed with numpy popcount(q AND d) on the raw 256-bit codes for (i) every
doc in the reference top-1000 and (ii) ndocs random docs -> must equal the reference / not beat the
1000th entry under the (score desc, row asc) order.
"""
import argparse
import numpy as np

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pack_ref(v):
    bits = (v > 0).reshape(*v.shape[:-1], 16, 8).astype(np.uint16)
    b = (bits << np.arange(8, dtype=np.uint16)).sum(-1).astype(np.uint8)
    return np.concatenate([b, ~b], -1)


def score(qc, dc):
    """qc (32,32) uint8, dc (n,128,32) uint8 -> (n,) int: sum_i max_j popcount(q_i AND d_j)."""
    a = POP[qc[None, :, None, :] & dc[:, None, :, :]].sum(-1, dtype=np.int32)   # (n,32,128)
    return a.max(-1).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True)
    ap.add_argument("--nq", type=int, default=20)
    ap.add_argument("--ndocs", type=int, default=20000)
    ap.add_argument("--k", type=int, default=1000)
    a = ap.parse_args()
    d = a.enc
    nt = np.fromfile(f"{d}/doc_ntok.u8", dtype=np.uint8); N = len(nt)
    off = np.fromfile(f"{d}/doc_off.i64", dtype=np.int64)
    codes = np.memmap(f"{d}/doc_codes.bin", dtype=np.uint8, mode="r", shape=(N, 128, 32))
    emb = np.memmap(f"{d}/doc_emb.f16", dtype=np.float16, mode="r", shape=(int(off[-1]), 128))
    assert off[0] == 0 and np.all(np.diff(off) == nt)
    rng = np.random.default_rng(0)
    sample = np.unique(np.concatenate([rng.choice(N, min(N, 5000), replace=False), [0, N - 1]]))
    for r in sample:
        c = codes[r]; n = nt[r]
        assert np.all(c[n:] == 0), r
        assert np.all(c[:n, 16:] == (~c[:n, :16])), r
        assert np.array_equal(c[:n], pack_ref(emb[off[r]:off[r] + n])), r
        nrm = np.linalg.norm(emb[off[r]:off[r] + n].astype(np.float32), axis=1)
        assert np.all(np.abs(nrm - 1) < 2e-3), r
    print(f"doc codes OK on {len(sample)} sampled docs (layout, padding, sign bits, unit norm)")
    qe = np.fromfile(f"{d}/q_emb.f16", dtype=np.float16).reshape(-1, 32, 128)
    qc = np.fromfile(f"{d}/q_codes.bin", dtype=np.uint8).reshape(-1, 32, 32)
    assert np.array_equal(qc, pack_ref(qe)); print(f"query codes OK ({len(qc)} queries)")
    try:
        ref = np.fromfile(f"{d}/results/ref_binary_top{a.k}.bin", dtype="<i4").reshape(-1, a.k, 2)
    except FileNotFoundError:
        print("no reference file yet"); return
    for qi in range(min(a.nq, len(ref))):
        rows, sc = ref[qi, :, 0], ref[qi, :, 1]
        assert len(np.unique(rows)) == a.k
        # order: score desc, row asc
        assert np.all((sc[:-1] > sc[1:]) | ((sc[:-1] == sc[1:]) & (rows[:-1] < rows[1:]))), qi
        s_ref = np.concatenate([score(qc[qi], np.asarray(codes[rows[i:i + 250]])) for i in range(0, a.k, 250)])
        assert np.array_equal(s_ref, sc), (qi, np.nonzero(s_ref != sc)[0][:5])
        rnd = rng.choice(N, a.ndocs, replace=False)
        rnd = rnd[~np.isin(rnd, rows)]
        s_r = np.concatenate([score(qc[qi], np.asarray(codes[np.sort(rnd[i:i + 500])])) for i in range(0, len(rnd), 500)])
        rs = np.concatenate([np.sort(rnd[i:i + 500]) for i in range(0, len(rnd), 500)])
        last_s, last_r = sc[-1], rows[-1]
        bad = (s_r > last_s) | ((s_r == last_s) & (rs < last_r))
        assert not bad.any(), (qi, rs[bad][:5], s_r[bad][:5])
    print(f"reference top-{a.k} OK for {min(a.nq, len(ref))} queries "
          f"(scores recomputed with numpy popcount; {a.ndocs} random docs per query never beat entry {a.k})")


if __name__ == "__main__":
    main()
