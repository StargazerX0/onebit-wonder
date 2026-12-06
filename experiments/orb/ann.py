#!/usr/bin/env python3
"""Baseline (c): approximate descriptor NN (FAISS IndexBinaryHNSW / IndexBinaryIVF) + the same voting.

usage: nice -n 10 python ann.py --seqs 00 02 05 06 --threads 32 [--kinds hnsw ivf]
Needs bf_top2_SS.bin from bf.py (exact reference). desc_recall_vs_exact = fraction of query descriptors
whose approximate top-1 distance equals the exact top-1 distance (tie-insensitive).
Knobs swept: HNSW efSearch (M=32, efConstruction=40); IVF nprobe (nlist = 4096).
"""
import argparse, os, sys, time
import numpy as np
import faiss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Seq, DATA, quality_fields, vote, write_rows, base_row, loadavg
from bf import VARIANTS

SWEEP = {'hnsw': [16, 32, 64, 128, 256, 512], 'ivf': [1, 4, 16, 64, 256]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='+', default=['00', '02', '05', '06'])
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--kinds', nargs='+', default=['hnsw', 'ivf'])
    ap.add_argument('--hnsw-m', type=int, default=32)
    ap.add_argument('--nlist', type=int, default=4096)
    a = ap.parse_args()
    nth = a.threads
    faiss.omp_set_num_threads(nth)
    for seq in a.seqs:
        s = Seq(seq)
        mp, qd = np.ascontiguousarray(s.map_desc), np.ascontiguousarray(s.query_desc)
        ex = np.fromfile(os.path.join(DATA, f'bf_top2_{seq}.bin'), np.uint32).reshape(-1, 5)
        assert len(ex) == len(qd)
        exd1 = ex[:, 2]
        qframe_of_row = s.frame[s.q0:s.q1]
        for kind in a.kinds:
            t = time.time()
            if kind == 'hnsw':
                ix = faiss.IndexBinaryHNSW(256, a.hnsw_m)
                ix.hnsw.efConstruction = 40
                ix.add(mp)
            else:
                q = faiss.IndexBinaryFlat(256)
                ix = faiss.IndexBinaryIVF(q, 256, a.nlist)
                rng = np.random.default_rng(0)
                tr = mp[rng.choice(len(mp), min(len(mp), 100 * a.nlist), replace=False)]
                ix.train(tr)
                ix.add(mp)
            tb = time.time() - t
            print(f'== seq {seq} {kind}: build {tb:.1f}s (threads {nth}, load {loadavg()})', flush=True)
            rows = []
            for knob in SWEEP[kind]:
                if kind == 'hnsw':
                    ix.hnsw.efSearch = knob
                else:
                    ix.nprobe = knob
                ix.search(qd[:2048], 2)
                la0 = loadavg()
                t = time.time(); D, I = ix.search(qd, 2); ts = time.time() - t
                D = D.astype(np.int64)
                I1 = np.where(I[:, 0] >= 0, I[:, 0], 0).astype(np.int64)
                D[I[:, 0] < 0, 0] = 999
                D[I[:, 1] < 0, 1] = 999
                drec = float((D[:, 0] == exd1).mean())
                for vname, f in VARIANTS.items():
                    keep = f(D.astype(np.float64)) & (I[:, 0] >= 0)
                    best, sc = vote(I1 + s.m0, keep, qframe_of_row, s)
                    knobname = f'efSearch={knob}' if kind == 'hnsw' else f'nprobe={knob}'
                    r = base_row(s, f'faiss_binary_{kind}', vname, knobname, nth)
                    r.update(quality_fields(best, sc, s))
                    r.update(desc_recall_vs_exact=round(drec, 4),
                             ms_per_qframe_batch=round(1e3 * ts / len(s.qframes), 3), build_s=round(tb, 1),
                             loadavg_1m=la0,
                             notes=(f'HNSW M={a.hnsw_m} efC=40' if kind == 'hnsw' else f'IVF nlist={a.nlist}, '
                                    f'trained on {min(len(mp), 100*a.nlist)} map desc') +
                                   f'; k=2 search of all {len(qd)} query desc; voting time not included')
                    rows.append(r)
                print(f'  {knob}: desc recall {drec:.4f}  {1e3*ts/len(s.qframes):.2f} ms/qframe  '
                      f'R@1(4m) d50 {rows[-2]["recall1_4m"]} ratio {rows[-1]["recall1_4m"]}', flush=True)
            write_rows(rows)
            del ix


if __name__ == '__main__':
    main()
