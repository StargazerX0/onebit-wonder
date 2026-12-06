"""PLAID baseline on the FULL MS MARCO collection with the official colbert-ai 0.2.22 (separate virtualenv).

  python plaid_full.py index  [--nranks 6]
  python plaid_full.py search --k 1000 [--ncells N --cst T --ndocs D] [--nq N] [--tag X] [--cpu]

Index: colbert-ir/colbertv2.0, doc_maxlen=180 (= the checkpoint's own value), query_maxlen=32, nbits=2, raw
collection.tsv (pid = line index).  colbert-ai encodes the passages itself.  The only change to colbert-ai is
the k-means: compute_faiss_kmeans() in colbert/indexing/collection_indexer.py is replaced by a torch GPU Lloyd
k-means (see README; original kept as collection_indexer.py.orig).
Search: one query at a time (PLAID's latency mode).  Per query, Searcher.encode (query encoder) and
Searcher.dense_search (candidate generation + centroid interaction + decompression + exact MaxSim) are timed
separately with cuda synchronisation.  Unset ncells / centroid_score_threshold / ndocs -> colbert-ai's
k-dependent defaults (k<=10: 1/0.5/256, k<=100: 2/0.45/1024, else 4/0.4/max(4k,4096)).
"""
import argparse, json, os, sys, time
import numpy as np

B = os.path.join(os.environ.get("BITCORE_DATA", "data"), "maxsim")
MODEL = f"{B}/model"
COLL = f"{B}/raw/msmarco/collection.tsv"
QUERIES = f"{B}/raw/msmarco/queries.dev.small.tsv"
QRELS = f"{B}/enc/msmarco_full/qrels.tsv"
ROOT = f"{B}/plaid_full"
INAME = "msmarco_full.nbits2.dl180"


def metrics(ranked, rels):
    out = {"MRR@10": 0.0, "R@50": 0.0, "R@100": 0.0, "R@1000": 0.0}; n = 0
    for r, rel in zip(ranked, rels):
        if not rel:
            continue
        n += 1
        for i, p in enumerate(r[:10]):
            if p in rel:
                out["MRR@10"] += 1 / (i + 1); break
        for k in (50, 100, 1000):
            out[f"R@{k}"] += len(rel & set(r[:k])) / len(rel)
    return {k: v / n for k, v in out.items()} | {"n_eval": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["index", "search"])
    ap.add_argument("--nranks", type=int, default=6)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--ncells", type=int, default=None)
    ap.add_argument("--cst", type=float, default=None)
    ap.add_argument("--ndocs", type=int, default=None)
    ap.add_argument("--nq", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cpu", action="store_true", help="CPU-only search (set CUDA_VISIBLE_DEVICES='')")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="Searcher.search_all: batched query encoding, then per-query dense_search")
    a = ap.parse_args()
    import torch
    from colbert import Indexer, Searcher
    from colbert.infra import Run, RunConfig, ColBERTConfig
    from colbert.data import Queries
    if a.mode == "index":
        t0 = time.time()
        with Run().context(RunConfig(nranks=a.nranks, experiment="plaid", root=ROOT)):
            cfg = ColBERTConfig(nbits=2, doc_maxlen=180, query_maxlen=32, root=ROOT)
            Indexer(checkpoint=MODEL, config=cfg).index(name=INAME, collection=COLL, overwrite=True)
        el = time.time() - t0
        print(f"PLAID index build: {el:.1f}s with nranks={a.nranks}", flush=True)
        json.dump({"index_build_s": el, "nranks": a.nranks}, open(f"{ROOT}/index_time.json", "w"))
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    rels = {}
    for l in open(QRELS):
        q, p, r = l.split("\t")
        if int(r) > 0:
            rels.setdefault(int(q), set()).add(int(p))
    with Run().context(RunConfig(nranks=1, experiment="plaid", root=ROOT, gpus=0 if a.cpu else 1)):
        over = {k: v for k, v in [("ncells", a.ncells), ("centroid_score_threshold", a.cst), ("ndocs", a.ndocs)] if v is not None}
        searcher = Searcher(index=INAME, config=ColBERTConfig(root=ROOT, **over))
        queries = Queries(path=QUERIES)
        qids = list(queries.keys())
        if a.nq:
            qids = qids[:a.nq]
        texts = [queries[q] for q in qids]
        sync = (lambda: torch.cuda.synchronize()) if not a.cpu else (lambda: None)
        for t in texts[:20]:                                  # warm-up
            searcher.search(t, k=a.k)
        enc_t, srch_t, res = [], [], []
        T0 = time.time()
        if a.all:
            sub = {q: queries[q] for q in qids}
            sync(); t0 = time.perf_counter()
            ranking = searcher.search_all(sub, k=a.k)
            sync(); wall_all = time.perf_counter() - t0
            res = [[p for p, *_ in ranking.data[q]] for q in qids]
            enc_t = [wall_all / len(qids)] * 0; srch_t = [wall_all / len(qids)] * len(qids); enc_t = [0.0] * len(qids)
        for t in ([] if a.all else texts):
            sync(); t0 = time.perf_counter()
            Q = searcher.encode(t)
            sync(); t1 = time.perf_counter()
            pids, ranks, scores = searcher.dense_search(Q, a.k)
            sync(); t2 = time.perf_counter()
            enc_t.append(t1 - t0); srch_t.append(t2 - t1); res.append(pids)
        wall = time.time() - T0
        c = searcher.config
        eff = {"ncells": c.ncells, "centroid_score_threshold": c.centroid_score_threshold, "ndocs": c.ndocs}
    # colbert-ai fills defaults inside dense_search without storing them in config -> reproduce the rule
    if a.k <= 10:
        dflt = (1, 0.5, 256)
    elif a.k <= 100:
        dflt = (2, 0.45, 1024)
    else:
        dflt = (4, 0.4, max(a.k * 4, 4096))
    eff = {"ncells": eff["ncells"] or dflt[0], "centroid_score_threshold": eff["centroid_score_threshold"] or dflt[1],
           "ndocs": eff["ndocs"] or dflt[2]}
    m = metrics([list(r) for r in res], [rels.get(int(q), set()) for q in qids])
    enc_t, srch_t = np.array(enc_t) * 1e3, np.array(srch_t) * 1e3
    tot = enc_t + srch_t
    out = {"k": a.k, **eff, "n_queries": len(texts), "device": "cpu" if a.cpu else torch.cuda.get_device_name(0),
           "threads": torch.get_num_threads(), "metrics": m,
           "search_ms_mean": srch_t.mean(), "search_ms_p50": float(np.percentile(srch_t, 50)), "search_ms_p99": float(np.percentile(srch_t, 99)),
           "encode_ms_mean": enc_t.mean(), "total_ms_mean": tot.mean(), "total_ms_p50": float(np.percentile(tot, 50)),
           "total_ms_p99": float(np.percentile(tot, 99)), "qps_search_only": 1e3 / srch_t.mean(), "qps_incl_encode": len(texts) / wall,
           "wall_s": wall, "load_avg": os.getloadavg()[0],
           "mode": "search_all (batched encode + per-query dense_search; encode included in all timings)" if a.all
                   else "one query at a time; encode and dense_search timed separately"}
    print(json.dumps(out), flush=True)
    od = f"{ROOT}/search"; os.makedirs(od, exist_ok=True)
    name = f"k{a.k}_nc{eff['ncells']}_t{eff['centroid_score_threshold']}_nd{eff['ndocs']}{'_cpu' if a.cpu else ''}{'_all' if a.all else ''}{a.tag}"
    json.dump(out, open(f"{od}/{name}.json", "w"), indent=1)
    rows = np.full((len(res), a.k), -1, dtype=np.int32)
    for i, r in enumerate(res):
        rows[i, :len(r)] = r
    np.save(f"{od}/{name}_rows.npy", rows)


if __name__ == "__main__":
    main()
