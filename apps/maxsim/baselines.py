#!/usr/bin/env python3
"""Exhaustive MaxSim reference + baselines on one GPU.

  python3 baselines.py float  --enc DIR [--nq N] [--impl torch|triton] [--qbatch B]
  python3 baselines.py binary --enc DIR [--nq N] [--qbatch B]
  python3 baselines.py rerank --enc DIR            (needs binary_top1000.npz from 'binary')

Outputs in DIR/results/: float_top1000.npz, binary_top1000.npz, ref_binary_top1000.bin
(N_q x 1000 x (int32 doc row, int32 score), little-endian, ties broken by lower doc row) and
result rows merged into <repo>/results/maxsim_baselines.csv (override with --csv).
"""
import argparse, csv, json, os, time
import numpy as np
import torch

from maxsim_lib import Corpus, build_segments, merge_segments, search, float_rerank, evaluate

CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "maxsim_baselines.csv")
FIELDS = ["corpus", "method", "params", "n_queries", "MRR@10", "nDCG@10", "R@100", "R@1000", "qps", "hardware"]


def hw():
    return f"1x {torch.cuda.get_device_name(0)} (torch {torch.__version__})"


def write_row(row):
    rows = []
    if os.path.exists(CSV):
        with open(CSV) as f:
            rows = [r for r in csv.DictReader(f)
                    if not (r["corpus"] == row["corpus"] and r["method"] == row["method"] and r["params"] == row["params"])]
    rows.append({k: row.get(k, "") for k in FIELDS})
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)


def fmt(m):
    return {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in m.items()}


def run_search(a, C, kind, exact):
    dev = torch.device("cuda")
    t0 = time.time()
    segs = build_segments(C, kind, dev, mode=a.bucket)
    if a.impl == "torch":          # fewer/larger GEMMs; triton path keeps per-chunk pieces (merge would need 2x memory)
        segs = merge_segments(segs)
    torch.cuda.synchronize()
    ntok_pad = sum(t.shape[0] * t.shape[1] for _, t in segs)
    print(f"built {kind} segments in {time.time()-t0:.1f}s: {len(segs)} buckets, "
          f"{ntok_pad} padded tokens ({ntok_pad/C.off[-1]:.3f}x real), "
          f"{torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
    nq = min(a.nq or C.Nq, C.Nq)
    Q = torch.from_numpy(C.q_emb()[:nq]).to(dev)
    if kind == "pm1":
        from maxsim_lib import unpack_pm1
        Q = unpack_pm1(torch.from_numpy(C.q_codes()[:nq]).to(dev))
    scorer = None
    if a.impl == "triton":
        from maxsim_triton import maxsim_scores_triton
        scorer = maxsim_scores_triton
    # warm-up (compilation / cuBLAS heuristics), not timed
    search(Q[:a.qbatch], segs[-1:], k=a.k, qbatch=a.qbatch, tok_budget=a.tok_budget, exact=exact, scorer=scorer)
    torch.cuda.synchronize()
    t0 = time.time()
    rows, scores = search(Q, segs, k=a.k, qbatch=a.qbatch, tok_budget=a.tok_budget, exact=exact, scorer=scorer,
                          log=lambda d: print(f"  {d}/{nq} queries {time.time()-t0:.1f}s", flush=True))
    torch.cuda.synchronize()
    el = time.time() - t0
    print(f"{kind} search: {nq} queries in {el:.2f}s = {nq/el:.1f} q/s", flush=True)
    return rows.numpy(), scores.numpy(), nq, el


def main():
    global CSV
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["float", "binary", "rerank"])
    ap.add_argument("--enc", required=True)
    ap.add_argument("--name", default=None, help="corpus name in CSV")
    ap.add_argument("--nq", type=int, default=0)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--qbatch", type=int, default=256)
    ap.add_argument("--tok_budget", type=int, default=1 << 19)
    ap.add_argument("--bucket", default="8")
    ap.add_argument("--impl", default="torch")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_csv", action="store_true")
    ap.add_argument("--csv", default=CSV, help="result CSV (rows with the same corpus/method/params are replaced)")
    a = ap.parse_args()
    CSV = a.csv
    C = Corpus(a.enc)
    name = a.name or os.path.basename(a.enc.rstrip("/"))
    rd = f"{a.enc}/results"; os.makedirs(rd, exist_ok=True)
    print(f"corpus {name}: N={C.N} tokens={C.off[-1]} Nq={C.Nq}", flush=True)

    if a.mode == "float":
        rows, scores, nq, el = run_search(a, C, "float", exact=False)
        np.savez(f"{rd}/float_top{a.k}{a.tag}.npz", rows=rows.astype(np.int32), scores=scores)
        m = evaluate(C, rows); print("float", fmt(m))
        params = f"impl={a.impl};fp16 GEMM fp32-sum;qbatch={a.qbatch};tok_chunk={a.tok_budget};bucket={a.bucket};k={a.k}"
        if not a.no_csv:
            write_row({"corpus": name, "method": "float_exhaustive_maxsim", "params": params, "n_queries": nq,
                       **fmt(m), "qps": f"{nq/el:.1f}", "hardware": hw()})

    elif a.mode == "binary":
        rows, scores, nq, el = run_search(a, C, "pm1", exact=True)
        np.savez(f"{rd}/binary_top{a.k}{a.tag}.npz", rows=rows.astype(np.int32), scores=scores.astype(np.int32))
        ref = np.stack([rows.astype(np.int32), scores.astype(np.int32)], axis=-1)   # (nq, k, 2)
        ref.astype("<i4").tofile(f"{rd}/ref_binary_top{a.k}{a.tag}.bin")
        m = evaluate(C, rows); print("binary", fmt(m))
        params = f"impl={a.impl} pm1-fp16 GEMM (exact int);qbatch={a.qbatch};tok_chunk={a.tok_budget};bucket={a.bucket};k={a.k}"
        if not a.no_csv:
            write_row({"corpus": name, "method": "binary_hamming_maxsim", "params": params, "n_queries": nq,
                       **fmt(m), "qps": f"{nq/el:.1f}", "hardware": hw()})

    else:  # rerank
        dev = torch.device("cuda")
        z = np.load(f"{rd}/binary_top1000.npz")
        brows = torch.from_numpy(z["rows"].astype(np.int64)).to(dev)
        nq = brows.shape[0]
        emb = torch.from_numpy(np.ascontiguousarray(C.emb_memmap())).to(dev)
        off = torch.from_numpy(C.off).to(dev); nt = torch.from_numpy(C.ntok.astype(np.int64)).to(dev)
        Q = torch.from_numpy(C.q_emb()[:nq]).to(dev)
        float_rerank(Q[:64], brows[:64, :100], emb, off, nt)   # warm-up
        for kp in [10, 20, 50, 100, 200, 1000]:
            bs = max(1, 32768 // kp)
            out = []
            torch.cuda.synchronize(); t0 = time.time()
            for q0 in range(0, nq, bs):
                r, _ = float_rerank(Q[q0:q0 + bs], brows[q0:q0 + bs, :kp], emb, off, nt)
                out.append(r)
            torch.cuda.synchronize(); el = time.time() - t0
            r = torch.cat(out).cpu().numpy()
            m = evaluate(C, r)
            print(f"binary top-{kp} -> float rerank: {fmt(m)}  rerank-only {nq/el:.0f} q/s", flush=True)
            if not a.no_csv:
                write_row({"corpus": name, "method": "binary_topk_then_float_rerank",
                           "params": f"k'={kp};qps column = float rerank stage only (torch gather+bmm, batch {bs} queries)",
                           "n_queries": nq, **fmt(m), "qps": f"{nq/el:.1f}", "hardware": hw()})


if __name__ == "__main__":
    main()
