#!/usr/bin/env python3
"""Relocalization protocol per sequence: MAP = frames [0,S), QUERIES = frames [S+GAP, end).

usage: python make_protocol.py [--data DATA] [--radius 4]
Writes into DATA:
  protocol_SS.json  split, frame and descriptor-row ranges, counts
  gt_SS.tsv         query_frame, is_positive (a map frame within R m of the query GT position, 3-D
                    Euclidean on the KITTI cam0 translation), n_map_within, map_frames_within (ranges
                    "a-b,c-d"), nearest_map_frame, nearest_dist_m, heading_diff_deg (angle between
                    the optical axes of query and nearest map frame), n_map_within10
Split choice (from the GT trajectories, see README): S is chosen so that the revisits fall after S and
the number of positive queries is (near-)maximal, preferring the larger map among equal choices.
"""
import argparse, json, os
import numpy as np

DATA = os.environ.get('ORB_DATA', os.path.join(os.environ.get('BITCORE_DATA', 'data'), 'orb', 'data'))

SPLIT = {'00': 1400, '02': 3500, '05': 1100, '06': 400}
GAP = 100


def ranges(ix):
    if len(ix) == 0:
        return '-'
    out, st, pr = [], ix[0], ix[0]
    for r in list(ix[1:]) + [None]:
        if r is None or r != pr + 1:
            out.append(f'{st}-{pr}' if pr != st else f'{st}')
            st = r
        pr = r
    return ','.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--radius', type=float, default=4.0)
    a = ap.parse_args()
    for s, S in SPLIT.items():
        ft = np.loadtxt(os.path.join(a.data, f'frames_{s}.tsv'), skiprows=1)
        P = np.loadtxt(os.path.join(a.data, f'poses_{s}.txt')).reshape(-1, 3, 4)
        F = len(P)
        xyz = P[:, :, 3]
        zax = P[:, :, 2]  # optical axis (camera z) in world
        first = ft[:, 1].astype(np.int64)
        nd = ft[:, 2].astype(np.int64)
        q = np.arange(S + GAP, F)
        D = np.linalg.norm(xyz[q][:, None, :] - xyz[:S][None, :, :], axis=2)
        near = D.argmin(1)
        nd_ = D[np.arange(len(q)), near]
        pos = nd_ <= a.radius
        cosang = np.clip((zax[q] * zax[near]).sum(1), -1, 1)
        head = np.degrees(np.arccos(cosang))
        with open(os.path.join(a.data, f'gt_{s}.tsv'), 'w') as f:
            f.write('query_frame\tis_positive\tn_map_within\tmap_frames_within\tnearest_map_frame\tnearest_dist_m'
                    '\theading_diff_deg\tn_map_within10\n')
            for i, fr in enumerate(q):
                w = np.nonzero(D[i] <= a.radius)[0]
                f.write(f'{fr}\t{int(pos[i])}\t{len(w)}\t{ranges(w)}\t{near[i]}\t{nd_[i]:.3f}\t{head[i]:.1f}'
                        f'\t{int((D[i] <= 10).sum())}\n')
        prot = dict(seq=s, split_S=S, gap=GAP, radius_m=a.radius, n_frames=F,
                    map_frames=[0, S], query_frames=[int(S + GAP), F],
                    map_desc_rows=[0, int(first[S])], query_desc_rows=[int(first[S + GAP]), int(first[-1] + nd[-1])],
                    n_map_desc=int(first[S]), n_query_desc=int(first[-1] + nd[-1] - first[S + GAP]),
                    n_query=len(q), n_pos=int(pos.sum()), n_neg=int((~pos).sum()),
                    n_pos_10m=int((nd_ <= 10).sum()),
                    n_pos_opposite_heading=int((pos & (head > 90)).sum()))
        json.dump(prot, open(os.path.join(a.data, f'protocol_{s}.json'), 'w'), indent=1)
        print(json.dumps(prot))


if __name__ == '__main__':
    main()
