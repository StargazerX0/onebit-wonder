#!/usr/bin/env python3
"""Load the ORB-SLAM2 DBoW2 vocabulary (ORBvoc.txt, k=10, L=6, TF-IDF, L1) into numpy arrays.

Text format (DBoW2 TemplatedVocabulary::loadFromTextFile as modified in ORB-SLAM2):
  line 1: k L scoring weighting
  line i>=2: parent isLeaf d0 .. d31 weight      -> node id i-1 (root = node 0, implicit)
Words are the leaves, numbered in file order. Children are kept in file order (DBoW2 order).
"""
import os
import numpy as np


def load_orbvoc(path, cache=None):
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    with open(path) as f:
        hdr = f.readline().split()
        k, L, scoring, weighting = map(int, hdr[:4])
        assert (scoring, weighting) == (0, 0), 'expected L1 scoring, TF-IDF weighting'
        a = np.array(f.read().split(), dtype=np.float64).reshape(-1, 35)
    nn = len(a) + 1
    parent = np.concatenate([[-1], a[:, 0]]).astype(np.int32)
    leaf = np.concatenate([[0], a[:, 1]]).astype(np.int32)
    nodes = np.zeros((nn, 32), np.uint8)
    nodes[1:] = a[:, 2:34].astype(np.uint8)
    weight = np.concatenate([[0], a[:, 34]])
    node_word = np.full(nn, -1, np.int32)
    lf = np.nonzero(leaf)[0]
    node_word[lf] = np.arange(len(lf), dtype=np.int32)
    word_weight = weight[lf].astype(np.float32)
    order = np.argsort(parent[1:], kind='stable') + 1  # children grouped by parent, file order kept
    child = order.astype(np.int32)
    cnt = np.bincount(parent[1:], minlength=nn)
    child_ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32)
    v = dict(nodes=nodes, child_ptr=child_ptr, child=child, node_word=node_word, word_weight=word_weight,
             k=np.int32(k), L=np.int32(L))
    if cache:
        np.savez(cache, **v)
    return v


if __name__ == '__main__':
    import sys
    v = load_orbvoc(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print('nodes', len(v['nodes']), 'words', len(v['word_weight']), 'k', v['k'], 'L', v['L'],
          'zero-weight words', int((v['word_weight'] <= 0).sum()))
