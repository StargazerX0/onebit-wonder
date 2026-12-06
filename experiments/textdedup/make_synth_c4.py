#!/usr/bin/env python3
"""Synthetic C4-format shards for a no-download quick run of minhash -> allpairs / minhash_lsh.

usage: make_synth_c4.py OUT_DIR [--docs 100000] [--shards 1] [--dup-frac 0.05] [--edit 0.02] [--short-frac 0.03] [--seed 0]

Writes OUT_DIR/c4-train.%05d-of-01024.json.gz (one JSON object per line: text, timestamp, url), i.e. the file
names `minhash RAW_DIR OUT_DIR N THREADS NSHARDS [TAG]` reads. Documents are random word sequences (100-400 words
from a 20,000-word vocabulary), so unrelated documents have Jaccard ~0. A --dup-frac fraction of documents are
copies of an earlier document with a random fraction (uniform in [0, 2*edit]) of their words replaced (planted
near-duplicates, exact 5-shingle Jaccard spread around the 0.8 threshold), and a
--short-frac fraction are 1-4 word documents, which give the degenerate (near-constant) 1-bit signatures discussed
in the README. Real web text has far more structure (templates, boilerplate); this only exercises the pipeline.
"""
import argparse, gzip, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--docs', type=int, default=100000)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--dup-frac', type=float, default=0.05)
    ap.add_argument('--edit', type=float, default=0.02)
    ap.add_argument('--short-frac', type=float, default=0.03)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    V = 20000
    vocab = [f'w{i}' for i in range(V)]
    docs, n_dup, n_short = [], 0, 0
    for i in range(a.docs):
        u = rng.random()
        if u < a.short_frac:
            w = rng.integers(0, V, rng.integers(1, 5)); n_short += 1
        elif u < a.short_frac + a.dup_frac and i > 0:
            w = docs[rng.integers(0, i)].copy()
            ed = rng.random(len(w)) < rng.uniform(0, 2 * a.edit)
            w[ed] = rng.integers(0, V, int(ed.sum())); n_dup += 1
        else:
            w = rng.integers(0, V, rng.integers(100, 401))
        docs.append(w)
    per = (a.docs + a.shards - 1) // a.shards
    for s in range(a.shards):
        fn = os.path.join(a.out, 'c4-train.%05d-of-01024.json.gz' % s)
        with gzip.open(fn, 'wt', encoding='utf-8', compresslevel=1) as f:
            for i in range(s * per, min(a.docs, (s + 1) * per)):
                text = ' '.join([vocab[t] for t in docs[i].tolist()])
                f.write(json.dumps({'text': text, 'timestamp': '2019-01-01T00:00:00Z',
                                    'url': f'https://example.org/doc{i}'}) + '\n')
    print(f'{a.docs} docs in {a.shards} shard(s) -> {a.out}: {n_dup} planted near-duplicates, {n_short} short docs')


if __name__ == '__main__':
    main()
