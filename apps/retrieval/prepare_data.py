#!/usr/bin/env python3
"""Retrieval dataset preparation.

Source: CohereLabs/msmarco-v2.1-embed-english-v3 (Hugging Face), passages_npy/*.npy
        (Cohere Embed English v3, 1024-d, stored as float16; embeddings licensed Apache-2.0).

Outputs (raw little-endian float32 / int32, row-major, no header) in --out:
  base_{tag}.f32      N x D   first N passages (global row order of files 00,01,...), L2-normalised
  queries.f32         10000 x D  held-out passages drawn with a fixed seed from global rows
                      [Q_POOL_START, Q_POOL_END) -- i.e. strictly OUTSIDE the first 10M rows,
                      so disjoint from every base set produced here. L2-normalised.
  queries_src_rows.i64  10000 int64 global source row of each query
  gt_{tag}.i32        10000 x 100 exact top-100 by inner product (FAISS IndexFlatIP, CPU), best first
  gt_dist_{tag}.f32   10000 x 100 the corresponding inner products
  meta.json / meta_{tag}.json

Paths: --raw (default $BITCORE_DATA/retrieval/raw/passages_npy) holds the downloaded
msmarco_v2.1_doc_segmented_00..07.npy files; --out (default $BITCORE_DATA/retrieval;
BITCORE_DATA defaults to ./data) receives the outputs and retrieval_prep.log.

Usage:
  python3 apps/retrieval/prepare_data.py --n 1000000 --tag 1M
  python3 apps/retrieval/prepare_data.py --n 10000000 --tag 10M
"""
import argparse, json, os, time, glob, sys
import numpy as np

DATA_ROOT = os.path.join(os.environ.get("BITCORE_DATA", "data"), "retrieval")
RAW = os.path.join(DATA_ROOT, "raw", "passages_npy")   # override with --raw
OUT = DATA_ROOT                                        # override with --out
NQ = 10000
SEED = 20261206
Q_POOL_START = 10_000_000          # queries come from rows >= 10M ...
Q_POOL_FILES = 8                   # ... up to the end of file 07
D = 1024


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + "[prepare_data] " + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "retrieval_prep.log"), "a") as f:
        f.write(line + "\n")


def open_files(nfiles):
    arrs = []
    for i in range(nfiles):
        p = os.path.join(RAW, "msmarco_v2.1_doc_segmented_%02d.npy" % i)
        a = np.load(p, mmap_mode="r")
        assert a.shape[1] == D and a.dtype == np.float16, (p, a.shape, a.dtype)
        arrs.append(a)
    offs = np.cumsum([0] + [a.shape[0] for a in arrs])
    return arrs, offs


def gather_rows(arrs, offs, start, stop):
    """Global rows [start, stop) as float32."""
    out = np.empty((stop - start, D), dtype=np.float32)
    pos = 0
    for a, o0, o1 in zip(arrs, offs[:-1], offs[1:]):
        s, e = max(start, o0), min(stop, o1)
        if s < e:
            out[pos:pos + e - s] = a[s - o0:e - o0]
            pos += e - s
    assert pos == stop - start
    return out


def normalize_(x):
    n = np.linalg.norm(x.astype(np.float64), axis=1, keepdims=True)
    assert (n > 0).all()
    x /= n.astype(np.float32)
    return x


def make_queries(arrs, offs):
    qpath = os.path.join(OUT, "queries.f32")
    rpath = os.path.join(OUT, "queries_src_rows.i64")
    pool_end = int(offs[Q_POOL_FILES])
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(np.arange(Q_POOL_START, pool_end), size=NQ, replace=False))
    if os.path.exists(qpath) and os.path.exists(rpath):
        old = np.fromfile(rpath, dtype=np.int64)
        assert np.array_equal(old, rows), "existing queries differ from deterministic selection"
        log("queries.f32 already exists and matches seed; reusing")
        return np.fromfile(qpath, dtype=np.float32).reshape(NQ, D), rows, pool_end
    q = np.empty((NQ, D), dtype=np.float32)
    for j, r in enumerate(rows):
        fi = np.searchsorted(offs, r, side="right") - 1
        q[j] = arrs[fi][r - offs[fi]]
    normalize_(q)
    q.tofile(qpath)
    rows.astype(np.int64).tofile(rpath)
    log(f"wrote queries.f32 ({NQ}x{D}) from rows [{Q_POOL_START},{pool_end}) seed={SEED}")
    return q, rows, pool_end


def main():
    global RAW, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--threads", type=int, default=208)
    ap.add_argument("--raw", default=RAW, help="directory with passages_npy/*.npy")
    ap.add_argument("--out", default=OUT, help="output directory")
    args = ap.parse_args()
    RAW, OUT = args.raw, args.out
    os.makedirs(OUT, exist_ok=True)
    assert args.n <= Q_POOL_START
    import faiss
    faiss.omp_set_num_threads(args.threads)

    arrs, offs = open_files(Q_POOL_FILES)
    log(f"opened {len(arrs)} source files, total rows {offs[-1]}")
    q, qrows, pool_end = make_queries(arrs, offs)

    t = time.time()
    base_path = os.path.join(OUT, f"base_{args.tag}.f32")
    x = gather_rows(arrs, offs, 0, args.n)
    normalize_(x)
    x.tofile(base_path)
    log(f"wrote {base_path} ({args.n}x{D}) in {time.time()-t:.1f}s")

    # exact ground truth
    index = faiss.IndexFlatIP(D)
    index.add(x)
    t = time.time()
    Dist, I = index.search(q, args.k)
    gt_s = time.time() - t
    assert (I >= 0).all()
    I.astype(np.int32).tofile(os.path.join(OUT, f"gt_{args.tag}.i32"))
    Dist.astype(np.float32).tofile(os.path.join(OUT, f"gt_dist_{args.tag}.f32"))
    log(f"exact GT k={args.k} via IndexFlatIP, {args.threads} threads: {gt_s:.1f}s")

    # tie diagnostics at the top-10 boundary (relevant for recall@10)
    ties10 = int((np.abs(Dist[:, 9] - Dist[:, 10]) <= 1e-6).sum())
    exact_dup_q = int((Dist[:, 0] >= 0.99999).sum())
    meta = dict(
        N=args.n, D=D, nq=NQ, k_gt=args.k,
        dataset="CohereLabs/msmarco-v2.1-embed-english-v3 (passages_npy), Cohere Embed English v3",
        url="https://huggingface.co/datasets/CohereLabs/msmarco-v2.1-embed-english-v3",
        license="Embeddings: Apache 2.0 (dataset card: 'The embeddings are provided as Apache 2.0. "
                "The text data, qrels etc. are provided following the license of MSMARCO v2.1')",
        source_dtype="float16 (converted to float32, then L2-normalised in float64 precision)",
        base_rows=f"global rows [0, {args.n}) in order of files msmarco_v2.1_doc_segmented_00.npy, 01, ...",
        queries=f"{NQ} passages sampled without replacement, numpy default_rng(seed={SEED}).choice, "
                f"from global rows [{Q_POOL_START}, {pool_end}) (files 05..07, i.e. outside the first 10M rows "
                "and hence disjoint from every base set); sorted by source row; source rows in queries_src_rows.i64",
        seed=SEED, metric="inner product on L2-normalised vectors (= cosine)",
        gt=f"exact top-{args.k} by inner product, faiss.IndexFlatIP (CPU, float32), best first; "
           f"gt_{args.tag}.i32 indices, gt_dist_{args.tag}.f32 scores",
        gt_seconds=gt_s, gt_threads=args.threads, faiss_version=faiss.__version__,
        queries_with_tie_at_rank10_11=ties10, queries_with_top1_score_ge_0_99999=exact_dup_q,
        format="raw little-endian, row-major, no header",
    )
    with open(os.path.join(OUT, f"meta_{args.tag}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    # combined meta.json
    mp = os.path.join(OUT, "meta.json")
    allm = json.load(open(mp)) if os.path.exists(mp) else {}
    allm[args.tag] = meta
    with open(mp, "w") as f:
        json.dump(allm, f, indent=2)
    log(f"meta written; ties at rank10/11: {ties10}; queries with near-duplicate top1: {exact_dup_q}")


if __name__ == "__main__":
    main()
