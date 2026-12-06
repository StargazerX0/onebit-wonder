#!/usr/bin/env python3
"""CPU baselines: FAISS IndexHNSWFlat, hnswlib, and exact IndexFlatIP.

Data come from prepare_data.py (raw float32, L2-normalised; metric = inner product).
For every efSearch: recall@10 vs the exact GT (|found ∩ true top-10| / 10, averaged over the
10,000 queries) and QPS measured
  (a) all 10,000 queries as one batch call using T threads (T in --batch-threads)
  (b) single thread (one batch call with 1 thread, i.e. queries processed one after another)
Each QPS number is the best of --repeats runs. Rows are merged into results/retrieval_hnsw.csv
(an existing row with the same method,N,params,threads,batch key is replaced).

Data directory: --data (default $BITCORE_DATA/retrieval, BITCORE_DATA defaults to ./data),
i.e. the --out directory of prepare_data.py. Indexes, run log and retrieval_runs.jsonl go there too.

Examples:
  python3 apps/retrieval/hnsw_baseline.py --tag 1M --lib faiss     # build (or load) + sweep
  python3 apps/retrieval/hnsw_baseline.py --tag 1M --lib hnswlib
  python3 apps/retrieval/hnsw_baseline.py --tag 1M --lib flat      # exact brute-force reference
"""
import argparse, csv, json, os, time
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(os.environ.get("BITCORE_DATA", "data"), "retrieval")   # override with --data
CSV = os.path.join(REPO, "results", "retrieval_hnsw.csv")                  # override with --csv
LOGF = os.path.join(DATA, "retrieval_prep.log")
RUNS = os.path.join(DATA, "retrieval_runs.jsonl")
D = 1024
NQ = 10000
EFS = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
FIELDS = ["method", "N", "D", "params", "threads", "batch", "recall_at_10", "qps", "build_seconds"]


def loadavg():
    return open("/proc/loadavg").read().split()[:3]


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[hnsw_baseline load={'/'.join(loadavg())}] " + msg
    print(line, flush=True)
    with open(LOGF, "a") as f:
        f.write(line + "\n")


def recall_at_10(I, gt):
    I = I[:, :10]
    g = gt[:, :10]
    hits = sum(len(np.intersect1d(a, b, assume_unique=False)) for a, b in zip(I, g))
    return hits / (10.0 * len(g))


def merge_csv(rows):
    old = []
    if os.path.exists(CSV):
        with open(CSV) as f:
            old = list(csv.DictReader(f))
    key = lambda r: (r["method"], str(r["N"]), r["params"], str(r["threads"]), str(r["batch"]))
    newkeys = {key(r) for r in rows}
    out = [r for r in old if key(r) not in newkeys] + rows
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: r[k] for k in FIELDS})


def timed(fn, repeats):
    best, res = float("inf"), None
    for _ in range(repeats):
        t = time.perf_counter()
        res = fn()
        best = min(best, time.perf_counter() - t)
    return best, res


def main():
    global DATA, CSV, LOGF, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lib", choices=["faiss", "hnswlib", "flat"], required=True)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--build-threads", type=int, default=208)
    ap.add_argument("--batch-threads", default="104,208")
    ap.add_argument("--efs", default=",".join(map(str, EFS)))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--st-queries", type=int, default=NQ, help="queries used for single-thread timing")
    ap.add_argument("--no-st", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--data", default=DATA, help="directory written by prepare_data.py")
    ap.add_argument("--csv", default=CSV, help="result CSV (rows are merged)")
    args = ap.parse_args()
    DATA, CSV = args.data, args.csv
    LOGF = os.path.join(DATA, "retrieval_prep.log")
    RUNS = os.path.join(DATA, "retrieval_runs.jsonl")

    meta = json.load(open(os.path.join(DATA, f"meta_{args.tag}.json")))
    N = meta["N"]
    q = np.fromfile(os.path.join(DATA, "queries.f32"), dtype=np.float32).reshape(NQ, D)
    gt = np.fromfile(os.path.join(DATA, f"gt_{args.tag}.i32"), dtype=np.int32).reshape(NQ, 100)
    efs = [int(e) for e in args.efs.split(",")]
    bthreads = [int(t) for t in args.batch_threads.split(",")]
    rows = []
    import faiss

    def record(method, params, threads, batch, rec, qps, build_s, extra=None):
        r = dict(method=method, N=N, D=D, params=params, threads=threads, batch=batch,
                 recall_at_10=f"{rec:.4f}", qps=f"{qps:.1f}",
                 build_seconds="" if build_s is None else f"{build_s:.1f}")
        rows.append(r)
        with open(RUNS, "a") as f:
            f.write(json.dumps(dict(r, time=time.strftime("%F %T"), loadavg=loadavg(), **(extra or {}))) + "\n")
        log(f"{method} N={N} {params} threads={threads} batch={batch} recall@10={rec:.4f} qps={qps:.1f}")

    if args.lib == "flat":
        x = np.fromfile(os.path.join(DATA, f"base_{args.tag}.f32"), dtype=np.float32).reshape(N, D)
        index = faiss.IndexFlatIP(D)
        index.add(x)
        for th in bthreads:
            faiss.omp_set_num_threads(th)
            s, (_, I) = timed(lambda: index.search(q, args.k), args.repeats)
            record("faiss_IndexFlatIP_exact", "k=10", th, NQ, recall_at_10(I, gt), NQ / s, None)
        merge_csv(rows)
        return

    pstr = f"M={args.M};efC={args.efc};"
    if args.lib == "faiss":
        ipath = os.path.join(DATA, f"faiss_hnsw_{args.tag}_M{args.M}_efc{args.efc}.index")
    else:
        ipath = os.path.join(DATA, f"hnswlib_{args.tag}_M{args.M}_efc{args.efc}.bin")
    bpath = ipath + ".build.json"

    if os.path.exists(ipath) and os.path.exists(bpath) and not args.rebuild:
        binfo = json.load(open(bpath))
        log(f"loading {ipath} (built in {binfo['build_seconds']:.1f}s with {binfo['threads']} threads)")
        if args.lib == "faiss":
            index = faiss.read_index(ipath)
        else:
            import hnswlib
            index = hnswlib.Index(space="ip", dim=D)
            index.load_index(ipath, max_elements=N)
    else:
        x = np.fromfile(os.path.join(DATA, f"base_{args.tag}.f32"), dtype=np.float32).reshape(N, D)
        log(f"building {args.lib} HNSW N={N} M={args.M} efC={args.efc} threads={args.build_threads}")
        t = time.perf_counter()
        if args.lib == "faiss":
            faiss.omp_set_num_threads(args.build_threads)
            index = faiss.IndexHNSWFlat(D, args.M, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = args.efc
            index.add(x)
        else:
            import hnswlib
            index = hnswlib.Index(space="ip", dim=D)
            index.init_index(max_elements=N, ef_construction=args.efc, M=args.M, random_seed=100)
            index.add_items(x, np.arange(N), num_threads=args.build_threads)
        build_s = time.perf_counter() - t
        binfo = dict(build_seconds=build_s, threads=args.build_threads, loadavg_end=loadavg(),
                     time=time.strftime("%F %T"))
        log(f"built in {build_s:.1f}s; saving to {ipath}")
        del x
        if args.lib == "faiss":
            faiss.write_index(index, ipath)
        else:
            index.save_index(ipath)
        json.dump(binfo, open(bpath, "w"), indent=2)
    build_s, build_th = binfo["build_seconds"], binfo["threads"]
    method = "faiss_IndexHNSWFlat" if args.lib == "faiss" else "hnswlib"

    def search(ef, th, qq):
        if args.lib == "faiss":
            faiss.omp_set_num_threads(th)
            index.hnsw.efSearch = ef
            return index.search(qq, args.k)[1]
        index.set_ef(max(ef, args.k))
        return index.knn_query(qq, k=args.k, num_threads=th)[0]

    for ef in efs:
        params = pstr + f"efSearch={ef};k={args.k};build_threads={build_th}"
        for th in bthreads:
            s, I = timed(lambda: search(ef, th, q), args.repeats)
            record(method, params, th, NQ, recall_at_10(I, gt), NQ / s, build_s)
        if not args.no_st:
            nst = args.st_queries
            s, I1 = timed(lambda: search(ef, 1, q[:nst]), args.repeats)
            # recall over the queries actually run single-threaded
            record(method, params + ("" if nst == NQ else f";st_queries={nst}"), 1, 1,
                   recall_at_10(I1, gt[:nst]), nst / s, build_s)
        merge_csv(rows)
    merge_csv(rows)
    log("done")


if __name__ == "__main__":
    main()
