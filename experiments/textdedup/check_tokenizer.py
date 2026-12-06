#!/usr/bin/env python3
"""Parity check: Python tokeniser (textlib.words) vs n_words written by minhash.cpp, for the first M docs of a shard.
usage: check_tokenizer.py INDEX_TSV SHARD M"""
import os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textlib
idx_path, shard, M = sys.argv[1], sys.argv[2], int(sys.argv[3])
nw = {}
with open(idx_path) as f:
    next(f)
    for ln in f:
        p = ln.split("\t", 4)
        if p[1] == shard and int(p[2]) < M:
            nw[int(p[2])] = int(p[3])
        elif nw and p[1] != shard:
            break
docs = textlib.fetch_lines(shard, list(nw))
bad = [(l, nw[l], len(textlib.words(docs[l]["text"]))) for l in sorted(nw) if len(textlib.words(docs[l]["text"])) != nw[l]]
print(f"checked {len(nw)} docs of {shard}: mismatches={len(bad)}", bad[:10])
