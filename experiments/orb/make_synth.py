#!/usr/bin/env python3
"""Synthetic ORB-like data for a no-download quick run of orb_reloc (random 256-bit descriptors, no images).

usage: make_synth.py OUT_DIR [--map-frames 300] [--query-frames 100] [--per-frame 2000] [--flip 0.08]
                     [--fresh 0.3] [--ref] [--threads 16] [--seed 0]
       make_synth.py OUT_DIR --check result.tsv      (after: orb_reloc ... out=result.tsv)

Writes into OUT_DIR:
  desc_synth.bin   n x 32 uint8, frame by frame (same layout as desc_SS.bin from extract_orb.py)
  frame_synth.u32  n uint32 frame ids. Frames [0, map-frames) are the map, the rest are queries (run orb_reloc with
                   S = map-frames and gap=0).
  truth_synth.txt  per query frame: the map frame it was derived from.
  bf_top2_synth.bin (with --ref) exact CPU top-2 for every query descriptor (orbcpu.cpp, needs AVX-512 VPOPCNTDQ),
                   in the record format orb_reloc's ref= option expects.
Each query frame copies the descriptors of one random map frame, flips every bit with probability --flip
(mean Hamming distance 256*flip, about 20 at 0.08) and replaces a --fresh fraction with unrelated random descriptors.
Uniformly random descriptors have no repeated texture, so this data says nothing about real-map behaviour.
"""
import argparse, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--map-frames', type=int, default=300)
    ap.add_argument('--query-frames', type=int, default=100)
    ap.add_argument('--per-frame', type=int, default=2000)
    ap.add_argument('--flip', type=float, default=0.08)
    ap.add_argument('--fresh', type=float, default=0.3)
    ap.add_argument('--ref', action='store_true')
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--check')
    a = ap.parse_args()
    truth_fn = os.path.join(a.out, 'truth_synth.txt')
    if a.check:
        truth = np.loadtxt(truth_fn, dtype=np.int64).reshape(-1)
        t = np.loadtxt(a.check, skiprows=1).reshape(-1, 6)
        best = t[:, 1].astype(np.int64)
        print(f'{len(t)} query frames, retrieved map frame == source frame for {int((best == truth).sum())}')
        return
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    F, Qf, D = a.map_frames, a.query_frames, a.per_frame
    mp = rng.integers(0, 256, (F * D, 32), dtype=np.uint8)
    src = rng.integers(0, F, Qf)
    q = mp.reshape(F, D, 32)[src].reshape(-1, 32).copy()
    bits = np.unpackbits(q, axis=1)
    bits ^= (rng.random(bits.shape) < a.flip).astype(np.uint8)
    q = np.packbits(bits, axis=1)
    fresh = rng.random(len(q)) < a.fresh
    q[fresh] = rng.integers(0, 256, (int(fresh.sum()), 32), dtype=np.uint8)
    desc = np.concatenate([mp, q])
    frame = np.repeat(np.arange(F + Qf, dtype=np.uint32), D)
    desc.tofile(os.path.join(a.out, 'desc_synth.bin'))
    frame.tofile(os.path.join(a.out, 'frame_synth.u32'))
    np.savetxt(truth_fn, src, fmt='%d')
    print(f'map {F} frames / {len(mp)} desc, queries {Qf} frames / {len(q)} desc -> {a.out}')
    if a.ref:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import orbcpu
        idx, dist = orbcpu.BFIndex(mp, a.threads).search(q, a.threads)
        rec = np.empty((len(q), 5), np.uint32)
        rec[:, 0] = np.arange(len(mp), len(desc), dtype=np.uint32)
        rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4] = idx[:, 0], dist[:, 0], idx[:, 1], dist[:, 1]
        rec.tofile(os.path.join(a.out, 'bf_top2_synth.bin'))
        print('wrote CPU exact top-2 reference bf_top2_synth.bin')


if __name__ == '__main__':
    main()
