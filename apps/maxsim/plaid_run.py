"""PLAID baseline with the official colbert-ai package (separate virtualenv).

  python plaid_run.py index  --data DATA_DIR --root ROOT [--nranks 4]
  python plaid_run.py search --data DATA_DIR --root ROOT --enc ENC_DIR [--k 1000]

Same checkpoint (colbert-ir/colbertv2.0), same doc_maxlen=128, nbits=2 (PLAID default in the paper),
ncells / centroid_score_threshold / ndocs left at colbert-ai's k-dependent defaults.
"""
import argparse, json, os, sys, time

MODEL = os.environ.get("COLBERT_MODEL", os.path.join(os.environ.get("BITCORE_DATA", "data"), "maxsim", "model"))


def make_inputs(data, root):
    os.makedirs(root, exist_ok=True)
    coll, qs = f"{root}/collection.tsv", f"{root}/queries.tsv"
    if not os.path.exists(coll):
        with open(f"{data}/docs.tsv") as f, open(coll, "w") as g:
            for line in f:
                row, _, text = line.rstrip("\n").split("\t", 2)
                g.write(f"{row}\t{text}\n")
    if not os.path.exists(qs):
        with open(f"{data}/queries.tsv") as f, open(qs, "w") as g:
            for i, line in enumerate(f):
                g.write(f"{i}\t{line.rstrip(chr(10)).split(chr(9), 1)[1]}\n")
    return coll, qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["index", "search"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--enc", default=None)
    ap.add_argument("--name", default="msmarco_2m")
    ap.add_argument("--nranks", type=int, default=1)
    ap.add_argument("--nbits", type=int, default=2)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--nq", type=int, default=0)
    a = ap.parse_args()
    from colbert import Indexer, Searcher
    from colbert.infra import Run, RunConfig, ColBERTConfig
    from colbert.data import Queries
    coll, qs = make_inputs(a.data, a.root)
    iname = f"{a.name}.nbits{a.nbits}.dl128"
    if a.mode == "index":
        t0 = time.time()
        with Run().context(RunConfig(nranks=a.nranks, experiment="plaid", root=a.root)):
            cfg = ColBERTConfig(nbits=a.nbits, doc_maxlen=128, query_maxlen=32, root=a.root)
            Indexer(checkpoint=MODEL, config=cfg).index(name=iname, collection=coll, overwrite=True)
        el = time.time() - t0
        print(f"PLAID index build: {el:.1f}s with nranks={a.nranks}")
        json.dump({"index_build_s": el, "nranks": a.nranks}, open(f"{a.root}/index_time_{iname}.json", "w"))
        return
    import numpy as np, torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from maxsim_lib import Corpus, evaluate
    with Run().context(RunConfig(nranks=1, experiment="plaid", root=a.root)):
        searcher = Searcher(index=iname, config=ColBERTConfig(root=a.root))
        queries = Queries(path=qs)
        qlist = list(queries.keys())
        if a.nq:
            qlist = qlist[:a.nq]
        texts = [queries[q] for q in qlist]
        # warm-up
        for t in texts[:20]:
            searcher.search(t, k=a.k)
        torch.cuda.synchronize(); t0 = time.time()
        res = [searcher.search(t, k=a.k) for t in texts]   # one query at a time (PLAID's latency mode)
        torch.cuda.synchronize(); el = time.time() - t0
    rows = np.full((len(texts), a.k), -1, dtype=np.int64)
    for i, (pids, ranks, scores) in enumerate(res):
        rows[i, :len(pids)] = pids
    C = Corpus(a.enc)
    m = evaluate(C, rows)
    cfgd = searcher.config
    params = (f"colbert-ai PLAID nbits={a.nbits};k={a.k};ncells={cfgd.ncells};"
              f"centroid_score_threshold={cfgd.centroid_score_threshold};ndocs={cfgd.ndocs};batch=1 query")
    print("PLAID", m, f"{len(texts)/el:.1f} q/s", params)
    np.save(f"{a.root}/plaid_top{a.k}.npy", rows)
    json.dump({"metrics": m, "qps": len(texts) / el, "params": params, "n_queries": len(texts)},
              open(f"{a.root}/plaid_search_k{a.k}.json", "w"))


if __name__ == "__main__":
    main()
