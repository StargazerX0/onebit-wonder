#!/usr/bin/env python3
"""Independent-seed control for estimator_check: usage estimator_seed_control.py estimator_check_1M.tsv SEEDTEST_DIR
(expects SEEDTEST_DIR/minhash_s{0..5}.u32 made with MINHASH_SEED=s bin/minhash raw SEEDTEST_DIR 1000000 3 3 s<s>)."""
import sys, numpy as np
tsv, d = sys.argv[1], sys.argv[2]
L=[l.split("\t") for l in open(tsv).read().splitlines()[1:]]
I=np.array([int(x[0]) for x in L]); J=np.array([int(x[1]) for x in L]); E=np.array([float(x[2]) for x in L])
for sd in range(6):
    try: m=np.memmap(f"{d}/minhash_s{sd}.u32",dtype=np.uint32,mode='r').reshape(-1,1024)
    except FileNotFoundError: continue
    est=(m[I]==m[J]).mean(1); b1=((m[I]&1)!=(m[J]&1)).mean(1); e1=1-2*b1
    out=[]
    for lo,hi in [(0.3,0.5),(0.5,0.7),(0.7,0.85),(0.85,1.01),(0,2)]:
        s=(E>=lo)&(E<hi); out.append(f"[{lo},{hi}) Jm {np.mean(est[s]-E[s]):+.4f} J1 {np.mean(e1[s]-E[s]):+.4f}")
    print("seed",sd," | ".join(out))
print("overall bias/RMSE per seed (all pairs):")
for sd in range(6):
    try: m=np.memmap(f"{d}/minhash_s{sd}.u32",dtype=np.uint32,mode='r').reshape(-1,1024)
    except FileNotFoundError: continue
    est=(m[I]==m[J]).mean(1); e1=1-2*((m[I]&1)!=(m[J]&1)).mean(1)
    print(f"seed {sd}: Jm bias {np.mean(est-E):+.4f} rmse {np.sqrt(np.mean((est-E)**2)):.4f} | J1 bias {np.mean(e1-E):+.4f} rmse {np.sqrt(np.mean((e1-E)**2)):.4f}")
