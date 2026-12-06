#!/usr/bin/env python3
"""Convert raw MS MARCO / BEIR files into a common layout:
  <out>/<corpus>/docs.tsv     row \t docid \t text   (row order == doc row order of every binary file)
  <out>/<corpus>/docids.txt   one docid per line (row order)
  <out>/<corpus>/queries.tsv  qid \t text           (query row order)
  <out>/<corpus>/qids.txt
  <out>/<corpus>/qrels.tsv    qid \t docid \t rel   (rel > 0 only)
MS MARCO subset rule (msmarco_2m): passages with pid < 2,000,000 (in pid order) followed by every
passage judged relevant in qrels.dev.small.tsv with pid >= 2,000,000 (ascending pid).
"""
import argparse, csv, json, os, sys

csv.field_size_limit(sys.maxsize)


def clean(t):
    return " ".join(t.replace("\t", " ").replace("\n", " ").replace("\r", " ").split())


def write_common(od, docs_iter, queries, qrels):
    os.makedirs(od, exist_ok=True)
    n = 0
    with open(f"{od}/docs.tsv", "w") as f, open(f"{od}/docids.txt", "w") as g:
        for did, text in docs_iter:
            f.write(f"{n}\t{did}\t{clean(text)}\n"); g.write(f"{did}\n"); n += 1
    with open(f"{od}/queries.tsv", "w") as f, open(f"{od}/qids.txt", "w") as g:
        for qid, text in queries:
            f.write(f"{qid}\t{clean(text)}\n"); g.write(f"{qid}\n")
    with open(f"{od}/qrels.tsv", "w") as f:
        for qid, did, rel in qrels:
            if rel > 0:
                f.write(f"{qid}\t{did}\t{rel}\n")
    print(od, "docs", n, "queries", len(queries), "qrels", sum(1 for x in qrels if x[2] > 0))


def msmarco(raw, od, first_n):
    qrels = []
    for line in open(f"{raw}/qrels.dev.small.tsv"):
        qid, _, pid, rel = line.split()
        qrels.append((qid, pid, int(rel)))
    queries = [tuple(l.rstrip("\n").split("\t", 1)) for l in open(f"{raw}/queries.dev.small.tsv")]
    extra = sorted({int(p) for _, p, r in qrels if r > 0 and int(p) >= first_n})

    def docs():
        want = set(extra)
        tail = {}
        with open(f"{raw}/collection.tsv") as f:
            for line in f:
                pid, text = line.rstrip("\n").split("\t", 1)
                p = int(pid)
                if p < first_n:
                    yield pid, text
                elif p in want:
                    tail[p] = text
        assert len(tail) == len(extra)
        for p in extra:
            yield str(p), tail[p]
    print("extra relevant passages appended:", len(extra))
    write_common(od, docs(), queries, qrels)


def beir(raw, od, split="test"):
    def docs():
        for line in open(f"{raw}/corpus.jsonl"):
            d = json.loads(line)
            title = d.get("title") or ""
            yield d["_id"], (title + " " + d["text"]).strip() if title else d["text"]
    qrels = []
    with open(f"{raw}/qrels/{split}.tsv") as f:
        next(f)
        for line in f:
            qid, did, rel = line.split("\t")
            qrels.append((qid, did, int(rel)))
    qset = {q for q, _, r in qrels if r > 0}
    queries = []
    for line in open(f"{raw}/queries.jsonl"):
        d = json.loads(line)
        if d["_id"] in qset:
            queries.append((d["_id"], d["text"]))
    write_common(od, docs(), queries, qrels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first_n", type=int, default=2_000_000)
    a = ap.parse_args()
    msmarco(f"{a.raw}/msmarco", f"{a.out}/msmarco_2m", a.first_n)
    for c in ["scifact", "fiqa"]:
        beir(f"{a.raw}/beir/{c}", f"{a.out}/{c}")
