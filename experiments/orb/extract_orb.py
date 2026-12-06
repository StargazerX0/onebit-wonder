#!/usr/bin/env python3
"""ORB extraction for KITTI odometry (left gray camera, image_0) -> flat binary files.

usage: nice -n 10 python extract_orb.py --kitti <dir containing dataset/sequences> --poses <dir with 00.txt..>
                                        [--seqs 00 02 05 06] [--procs 32] [--out DATA]
Writes per sequence SS into --out:
  desc_SS.bin   n x 32 uint8   (descriptor bytes exactly as OpenCV returns them; frames in order)
  frame_SS.u32  n uint32       (frame id of each descriptor row)
  kp_SS.f32     n x 4 float32  (x, y, octave, angle[deg])
  poses_SS.txt  copy of KITTI GT poses (3x4 row-major per line, camera-to-world of cam0)
  frames_SS.tsv frame, first_desc_row, n_desc, tx, ty, tz
"""
import argparse, os, shutil, sys, time
from multiprocessing import Pool
import numpy as np
import cv2

DATA = os.environ.get('ORB_DATA', os.path.join(os.environ.get('BITCORE_DATA', 'data'), 'orb', 'data'))

ORB_PARAMS = dict(nfeatures=2000, scaleFactor=1.2, nlevels=8, edgeThreshold=31, firstLevel=0, WTA_K=2,
                  patchSize=31, fastThreshold=20)  # scoreType = HARRIS (OpenCV default)


def _init():
    cv2.setNumThreads(1)
    global ORB
    ORB = cv2.ORB_create(**ORB_PARAMS)


def _work(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError('cannot read ' + path)
    kps, desc = ORB.detectAndCompute(img, None)
    if desc is None:
        desc = np.zeros((0, 32), np.uint8)
    kp = np.array([(k.pt[0], k.pt[1], k.octave, k.angle) for k in kps], np.float32).reshape(-1, 4)
    assert len(kp) == len(desc) and desc.shape[1] == 32 and desc.dtype == np.uint8
    return kp, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kitti', required=True)
    ap.add_argument('--poses', required=True)
    ap.add_argument('--seqs', nargs='+', default=['00', '02', '05', '06'])
    ap.add_argument('--procs', type=int, default=32)
    ap.add_argument('--out', default=DATA)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print('opencv', cv2.__version__, 'ORB params', ORB_PARAMS, flush=True)
    for s in a.seqs:
        idir = os.path.join(a.kitti, 'dataset', 'sequences', s, 'image_0')
        files = sorted(f for f in os.listdir(idir) if f.endswith('.png'))
        poses = np.loadtxt(os.path.join(a.poses, f'{s}.txt'))
        assert len(files) == len(poses), (s, len(files), len(poses))
        assert files[0] == '000000.png' and files[-1] == '%06d.png' % (len(files) - 1)
        t0 = time.time()
        with Pool(a.procs, initializer=_init) as pool:
            res = pool.map(_work, [os.path.join(idir, f) for f in files], chunksize=4)
        dt = time.time() - t0
        n = np.array([len(d) for _, d in res])
        first = np.concatenate([[0], np.cumsum(n)[:-1]])
        desc = np.concatenate([d for _, d in res])
        kp = np.concatenate([k for k, _ in res])
        frame = np.repeat(np.arange(len(res), dtype=np.uint32), n)
        desc.tofile(os.path.join(a.out, f'desc_{s}.bin'))
        frame.tofile(os.path.join(a.out, f'frame_{s}.u32'))
        kp.astype(np.float32).tofile(os.path.join(a.out, f'kp_{s}.f32'))
        shutil.copyfile(os.path.join(a.poses, f'{s}.txt'), os.path.join(a.out, f'poses_{s}.txt'))
        with open(os.path.join(a.out, f'frames_{s}.tsv'), 'w') as f:
            f.write('frame\tfirst_desc_row\tn_desc\ttx\tty\ttz\n')
            for i in range(len(res)):
                f.write(f'{i}\t{first[i]}\t{n[i]}\t{poses[i,3]:.6f}\t{poses[i,7]:.6f}\t{poses[i,11]:.6f}\n')
        print(f'seq {s}: frames={len(res)} descriptors={len(desc)} mean/frame={n.mean():.1f} min={n.min()} '
              f'max={n.max()}  wall={dt:.1f}s with {a.procs} procs', flush=True)


if __name__ == '__main__':
    main()
