#!/usr/bin/env python3
"""Baseline (a): bag of binary words, DBoW2 algorithm with the ORB-SLAM2 vocabulary (ORBvoc.txt).

Re-implementation (no maintained Python binding/OpenCV C++ headers here) of exactly what DBoW2 does:
  transform: descend the k=10, L=6 tree, first child with min Hamming distance (orbcpu.cpp voc_transform);
  BowVector: v[w] += idf(w) for every feature whose word has idf > 0, then L1-normalise (TF-IDF);
  score:     L1Scoring  s(v,w) = 1 - 0.5*|v - w|_1 = sum_common min(v_i, w_i)  (inverted file);
  retrieval: best map frame = argmax score (lowest frame id on ties); PR threshold over that raw score.
No temporal consistency / geometric verification (applied equally to all baselines: none).

usage: nice -n 10 python bow.py --voc ORBvoc.txt --seqs 00 02 05 06 --threads 32 [--lat-frames 200]
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orbcpu
from vocab import load_orbvoc
from common import Seq, DATA, quality_fields, write_rows, base_row, loadavg


def bow_vectors(words, frame_of_row, f0, nf, idf):
    """CSR of L1-normalised TF-IDF BoW vectors, frames f0..f0+nf-1."""
    nw = len(idf)
    ok = (words >= 0) & (idf[np.maximum(words, 0)] > 0)
    key = (frame_of_row[ok].astype(np.int64) - f0) * nw + words[ok]
    u, c = np.unique(key, return_counts=True)
    fr = u // nw; w = (u % nw).astype(np.int32)
    v = (c * idf[w]).astype(np.float64)
    tot = np.bincount(fr, weights=v, minlength=nf)
    v = (v / tot[fr]).astype(np.float32)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(fr, minlength=nf))]).astype(np.int64)
    return ptr, w, v


def inverted(ptr, w, v, nwords):
    fr = np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), np.diff(ptr))
    o = np.argsort(w, kind='stable')
    wp = np.concatenate([[0], np.cumsum(np.bincount(w, minlength=nwords))]).astype(np.int64)
    return dict(word_ptr=wp, post_frame=np.ascontiguousarray(fr[o]), post_val=np.ascontiguousarray(v[o]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voc', default=os.path.join(os.environ.get('BITCORE_DATA', 'data'), 'orb', 'raw', 'vocab', 'ORBvoc.txt'))
    ap.add_argument('--seqs', nargs='+', default=['00', '02', '05', '06'])
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--lat-frames', type=int, default=200)
    a = ap.parse_args()
    nth = a.threads
    voc = load_orbvoc(a.voc, os.path.join(DATA, 'orbvoc.npz'))
    idf = voc['word_weight']
    nwords = len(idf)
    print('vocabulary: nodes', len(voc['nodes']), 'words', nwords, flush=True)
    for seq in a.seqs:
        s = Seq(seq)
        la0 = loadavg()
        # ---- map (offline database build)
        t = time.time()
        mw = orbcpu.voc_transform(voc, s.map_desc, nth)
        mptr, mword, mval = bow_vectors(mw, s.frame[s.m0:s.m1], 0, s.S, idf)
        inv = inverted(mptr, mword, mval, nwords)
        tb = time.time() - t
        # ---- queries, batch mode (all query frames)
        t0 = time.time()
        qw = orbcpu.voc_transform(voc, s.query_desc, nth)
        t1 = time.time()
        qptr, qword, qval = bow_vectors(qw, s.frame[s.q0:s.q1], s.qframes[0], len(s.qframes), idf)
        t2 = time.time()
        best, score, _ = orbcpu.bow_query(inv, s.S, qptr, qword, qval, nth)
        t3 = time.time()
        nq = len(s.qframes)
        print(f'== seq {seq}: map build {tb:.2f}s; batch per qframe: transform {1e3*(t1-t0)/nq:.3f} ms, '
              f'bowvec {1e3*(t2-t1)/nq:.3f} ms, score {1e3*(t3-t2)/nq:.3f} ms (threads {nth}, load {la0})', flush=True)
        # ---- per-frame latency, single thread (the whole pipeline for one frame)
        sub = s.qframes[np.linspace(0, nq - 1, a.lat_frames).round().astype(int)]
        lat = []
        for fr in sub:
            r0, r1 = s.first[fr], s.first[fr] + s.nd[fr]
            t = time.time()
            w1 = orbcpu.voc_transform(voc, s.desc[r0:r1], 1)
            p1, ww, vv = bow_vectors(w1, s.frame[r0:r1], fr, 1, idf)
            b1, sc1, _ = orbcpu.bow_query(inv, s.S, p1, ww, vv, 1)
            lat.append(time.time() - t)
            assert b1[0] == best[fr - s.qframes[0]]
        lat = np.array(lat) * 1e3
        r = base_row(s, 'bow_dbow2_orbvoc', 'tfidf_L1', 'k10L6', nth)
        r.update(quality_fields(best, score, s))
        r.update(desc_recall_vs_exact='', ms_per_qframe_batch=round(1e3 * (t3 - t0) / nq, 4),
                 ms_per_qframe_latency=round(float(np.median(lat)), 4), latency_threads=1, build_s=round(tb, 2),
                 loadavg_1m=la0,
                 notes=f'DBoW2 algorithm re-implemented (C++/numpy) with ORB-SLAM2 ORBvoc.txt ({nwords} words); '
                       f'batch = transform+bowvec+inverted-file score over all {nq} query frames with {nth} thr; '
                       f'latency = median single-frame pipeline, 1 thread, {len(sub)} frames; build_s = map '
                       f'transform+BoW+inverted file')
        print({k: r[k] for k in ['recall1_4m', 'maxrec_p100_4m', 'ap_4m', 'recall1_10m', 'maxrec_p100_10m',
                                 'ms_per_qframe_batch', 'ms_per_qframe_latency']}, flush=True)
        write_rows([r])


if __name__ == '__main__':
    main()
