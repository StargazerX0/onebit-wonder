"""Independent numpy checks of enc/msmarco_full and its binary reference (no torch).

  python verify_full.py [--enc DIR] [--nq 300] [--ndocs 3000]
1. files: sizes, offsets == cumsum(ntok), doc_bits == sign bits of doc_emb (LSB-first), unit norm, query bits.
2. reference: for the first nq queries recompute score(q,d) = Σ_i max_j (128 - popcount(q_i XOR d_j)) with
   numpy popcount over the doc's real tokens for (i) all 1000 reference entries (must equal) and (ii) ndocs
   random docs (must not beat entry 1000 under (score desc, pid asc)); check ordering.
"""
import argparse, os
import numpy as np

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pack_ref(v):
    bits = (v > 0).reshape(*v.shape[:-1], 16, 8).astype(np.uint16)
    return (bits << np.arange(8, dtype=np.uint16)).sum(-1).astype(np.uint8)


def doc_scores(qb, bits, off, pids):
    """qb (32,16) uint8; returns int scores for pids."""
    out = np.empty(len(pids), dtype=np.int64)
    for n, p in enumerate(pids):
        d = np.asarray(bits[off[p]:off[p + 1]])                          # (nt,16)
        ham = POP[qb[:, None, :] ^ d[None, :, :]].sum(-1, dtype=np.int32)  # (32,nt)
        out[n] = (128 - ham.min(1)).sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default=os.path.join(os.environ.get("BITCORE_DATA", "data"), "maxsim", "enc", "msmarco_full"))
    ap.add_argument("--nq", type=int, default=300)
    ap.add_argument("--ndocs", type=int, default=3000)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--files_only", action="store_true")
    a = ap.parse_args(); d = a.enc
    nt = np.fromfile(f"{d}/doc_ntok.u8", dtype=np.uint8); N = len(nt)
    off = np.fromfile(f"{d}/doc_off.i64", dtype=np.int64); T = int(off[-1])
    assert N == 8841823 and off[0] == 0 and np.array_equal(np.diff(off), nt.astype(np.int64))
    emb = np.memmap(f"{d}/doc_emb.f16", dtype=np.float16, mode="r", shape=(T, 128))
    bits = np.memmap(f"{d}/doc_bits.bin", dtype=np.uint8, mode="r", shape=(T, 16))
    rng = np.random.default_rng(0)
    sample = np.unique(np.concatenate([rng.choice(N, 20000, replace=False), [0, 1, N // 2, N - 2, N - 1]]))
    for p in sample:
        e = np.asarray(emb[off[p]:off[p + 1]])
        assert np.array_equal(np.asarray(bits[off[p]:off[p + 1]]), pack_ref(e)), p
        nrm = np.linalg.norm(e.astype(np.float32), axis=1)
        assert np.all(np.abs(nrm - 1) < 2e-3), (p, nrm.min(), nrm.max())
    print(f"doc files OK on {len(sample)} sampled docs (offsets, sign bits LSB-first, unit norm); N={N} T={T}")
    qe = np.fromfile(f"{d}/q_emb.f16", dtype=np.float16).reshape(-1, 32, 128)
    qb = np.fromfile(f"{d}/q_bits.bin", dtype=np.uint8).reshape(-1, 32, 16)
    assert len(qe) == 6980 and np.array_equal(qb, pack_ref(qe))
    assert np.all(np.abs(np.linalg.norm(qe.astype(np.float32), axis=-1) - 1) < 2e-3)
    print(f"query files OK ({len(qe)} queries)")
    if a.files_only:
        return
    ref = np.fromfile(f"{d}/results/ref_binary_top{a.k}.bin", dtype="<i4").reshape(-1, a.k, 2)
    assert ref.shape[0] == 6980
    for qi in range(a.nq):
        rows, sc = ref[qi, :, 0].astype(np.int64), ref[qi, :, 1].astype(np.int64)
        assert len(np.unique(rows)) == a.k
        assert np.all((sc[:-1] > sc[1:]) | ((sc[:-1] == sc[1:]) & (rows[:-1] < rows[1:]))), qi
        assert np.array_equal(doc_scores(qb[qi], bits, off, rows), sc), qi
        rnd = rng.choice(N, a.ndocs, replace=False); rnd = rnd[~np.isin(rnd, rows)]
        s = doc_scores(qb[qi], bits, off, rnd)
        bad = (s > sc[-1]) | ((s == sc[-1]) & (rnd < rows[-1]))
        assert not bad.any(), (qi, rnd[bad][:5])
    print(f"reference top-{a.k} OK for {a.nq} queries: {a.nq*a.k} entries recomputed with numpy popcount, "
          f"{a.ndocs} random docs/query never beat entry {a.k}")


if __name__ == "__main__":
    main()
