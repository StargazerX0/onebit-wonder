#!/usr/bin/env python3
"""Baseline (b): exact brute-force Hamming matching against the whole map + per-frame voting.

usage: nice -n 10 python bf.py --seqs 00 02 05 06 --threads 32 [--lat-frames 200] [--faiss-frames 20]
For each sequence:
  * exact top-2 (AVX-512 kernel in orbcpu.cpp) for EVERY query descriptor vs all map descriptors,
    batch mode, timed -> ms per query frame (batch);
  * per-frame latency: the same search called one query frame at a time on --lat-frames evenly
    spaced query frames (subset written to bf_subset_SS.txt);
  * correctness: scalar reference on 2000 random query descriptors (must match element-exactly);
    FAISS IndexBinaryFlat(k=2) on --faiss-frames frames: timing reference + distance check;
  * writes DATA/bf_top2_SS.bin: one record per query descriptor, 5 x uint32 little-endian:
      query_desc_row, map_row1, d1, map_row2, d2       (rows = global rows of desc_SS.bin;
      exact (distance,row) lexicographic top-2: ties -> lowest map row)
  * voting variants: d50 (d1 <= 50), d50_ratio0.8 (d1 <= 50 and d1 < 0.8*d2).
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orbcpu
from common import Seq, DATA, quality_fields, vote, write_rows, base_row, loadavg

VARIANTS = {'d50': lambda d: d[:, 0] <= 50,
            'd50_ratio0.8': lambda d: (d[:, 0] <= 50) & (d[:, 0] < 0.8 * d[:, 1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='+', default=['00', '02', '05', '06'])
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--lat-frames', type=int, default=200)
    ap.add_argument('--faiss-frames', type=int, default=20)
    ap.add_argument('--batch', type=int, default=262144)
    a = ap.parse_args()
    nth = a.threads
    for seq in a.seqs:
        s = Seq(seq)
        mp, qd = s.map_desc, s.query_desc
        print(f'== seq {seq}: map {s.S} frames {len(mp)} desc; queries {len(s.qframes)} frames {len(qd)} desc; '
              f'load {loadavg()}', flush=True)
        t = time.time(); ix = orbcpu.BFIndex(mp, nth); tb = time.time() - t
        ix.search(qd[:4096], nth)  # warm-up
        la0 = loadavg()
        idx = np.empty((len(qd), 2), np.uint32); dist = np.empty((len(qd), 2), np.uint32)
        t = time.time()
        for b in range(0, len(qd), a.batch):
            idx[b:b + a.batch], dist[b:b + a.batch] = ix.search(qd[b:b + a.batch], nth)
        tbatch = time.time() - t
        pairs = len(qd) * len(mp)
        print(f'batch: {tbatch:.1f}s  {pairs/tbatch:.3e} pairs/s  {1e3*tbatch/len(s.qframes):.2f} ms/qframe  '
              f'(threads {nth}, load {la0}->{loadavg()})', flush=True)
        # element-exact check vs scalar reference
        rng = np.random.default_rng(0)
        chk = np.sort(rng.choice(len(qd), 2000, replace=False))
        ri, rd = orbcpu.bf_top2_ref(qd[chk], mp, nth)
        ok = (ri == idx[chk]).all() and (rd == dist[chk]).all()
        print('scalar reference check on 2000 query desc:', 'PASS' if ok else 'FAIL', flush=True)
        assert ok
        # save top-2
        rec = np.empty((len(qd), 5), np.uint32)
        rec[:, 0] = np.arange(s.q0, s.q1, dtype=np.uint32)
        rec[:, 1] = idx[:, 0] + s.m0; rec[:, 2] = dist[:, 0]
        rec[:, 3] = idx[:, 1] + s.m0; rec[:, 4] = dist[:, 1]
        rec.tofile(os.path.join(DATA, f'bf_top2_{seq}.bin'))
        # per-frame latency on an evenly spaced subset
        sub = s.qframes[np.linspace(0, len(s.qframes) - 1, a.lat_frames).round().astype(int)]
        np.savetxt(os.path.join(DATA, f'bf_subset_{seq}.txt'), sub, fmt='%d')
        lat = []
        for fr in sub:
            q = s.desc[s.first[fr]:s.first[fr] + s.nd[fr]]
            t = time.time(); li, ld = ix.search(q, nth); lat.append(time.time() - t)
            r0 = s.first[fr] - s.q0
            assert (li == idx[r0:r0 + len(q)]).all() and (ld == dist[r0:r0 + len(q)]).all()
        lat = np.array(lat) * 1e3
        print(f'latency over {len(sub)} frames: mean {lat.mean():.2f} ms median {np.median(lat):.2f} p90 '
              f'{np.percentile(lat, 90):.2f} (threads {nth})', flush=True)
        # FAISS reference
        frow = None
        try:
            import faiss
            faiss.omp_set_num_threads(nth)
            fi = faiss.IndexBinaryFlat(256); fi.add(np.ascontiguousarray(mp))
            fs = sub[:a.faiss_frames]
            rows = np.concatenate([np.arange(s.first[f], s.first[f] + s.nd[f]) for f in fs])
            fq = np.ascontiguousarray(s.desc[rows])
            fi.search(fq[:256], 2)
            t = time.time(); fD, fI = fi.search(fq, 2); tf = time.time() - t
            r = rows - s.q0
            dok = (fD.astype(np.uint32) == dist[r]).all()
            iok = (fI == idx[r]).mean()
            print(f'FAISS IndexBinaryFlat k=2 on {len(fs)} frames: {1e3*tf/len(fs):.1f} ms/qframe, '
                  f'{len(fq)*len(mp)/tf:.3e} pairs/s; distances equal: {dok}; index equal frac {iok:.5f}', flush=True)
            frow = (1e3 * tf / len(fs), dok, iok, len(fs))
        except ImportError:
            pass
        # voting + quality
        qframe_of_row = s.frame[s.q0:s.q1]
        rows = []
        for vname, f in VARIANTS.items():
            keep = f(dist.astype(np.float64))
            t = time.time(); best, sc = vote(idx[:, 0].astype(np.int64) + s.m0, keep, qframe_of_row, s); tv = time.time() - t
            r = base_row(s, 'bf_exact_avx512', vname, 'exact', nth)
            r.update(quality_fields(best, sc, s))
            r.update(desc_recall_vs_exact=1.0, ms_per_qframe_batch=round(1e3 * (tbatch + tv) / len(s.qframes), 3),
                     ms_per_qframe_latency=round(float(np.median(lat)), 3), latency_threads=nth, build_s=round(tb, 3),
                     loadavg_1m=la0,
                     notes=f'all {len(s.qframes)} query frames searched exactly ({pairs/tbatch:.3e} pairs/s); '
                           f'latency = median over {len(sub)} single-frame calls; vote time incl. in batch '
                           f'({1e3*tv/len(s.qframes):.3f} ms/frame); kept {keep.mean():.3f} of matches')
            rows.append(r)
            print(vname, {k: r[k] for k in ['recall1_4m', 'maxrec_p100_4m', 'ap_4m', 'recall1_10m',
                                             'maxrec_p100_10m', 'ms_per_qframe_batch']}, flush=True)
            if frow:
                r2 = dict(r); r2['method'] = 'bf_exact_faiss_flat'
                r2.update(ms_per_qframe_batch=round(frow[0], 2), ms_per_qframe_latency='', build_s='',
                          notes=f'FAISS IndexBinaryFlat k=2 timed on {frow[3]} query frames only (extrapolated '
                                f'ms/frame); same exact results (distances equal: {frow[1]}, index equal frac '
                                f'{frow[2]:.5f} - differs only on ties); quality = exact result')
                rows.append(r2)
        write_rows(rows)
        del ix


if __name__ == '__main__':
    main()
