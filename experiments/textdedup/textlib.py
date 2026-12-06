"""Shared helpers: tokenisation identical to minhash.cpp, exact 5-shingle Jaccard, document fetch-back.

Tokeniser (must match minhash.cpp): word chars = ASCII [A-Za-z0-9] plus every non-ASCII code point not in
the separator table below; lower-casing only for ASCII, Latin-1 U+00C0-00DE (not U+00D7), Greek U+0391-03A9,
Cyrillic U+0400-042F.
"""
import gzip
import json
import os
import re
import subprocess

DATA_DIR = os.environ.get("TEXTDEDUP_DATA", os.path.join(os.environ.get("BITCORE_DATA", "data"), "textdedup"))
RAW_DIR = os.path.join(DATA_DIR, "raw")

_SEP = ("\x00-\x2f\x3a-\x40\x5b-\x60\x7b-\xbf\xd7\xf7\ud800-\udfff\u2000-\u206f\u2e00-\u2e7f\u3000-\u303f"
        "\ufe10-\ufe1f\ufe30-\ufe4f\ufeff\ufffd\uff01-\uff0f\uff1a-\uff20\uff3b-\uff40\uff5b-\uff65")
_WORD_RE = re.compile("[^" + _SEP + "]+")
_LOWER = {c: c + 32 for c in range(ord("A"), ord("Z") + 1)}
_LOWER.update({c: c + 32 for c in range(0xC0, 0xDF) if c != 0xD7})
_LOWER.update({c: c + 32 for c in range(0x391, 0x3AA) if c != 0x3A2})
_LOWER.update({c: c + 32 for c in range(0x410, 0x430)})
_LOWER.update({c: c + 80 for c in range(0x400, 0x410)})


def words(text):
    return _WORD_RE.findall(text.translate(_LOWER))


def shingles(text, k=5):
    w = words(text)
    if len(w) < k:
        return {tuple(w)}
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def load_index_rows(rows, index_path=None):
    """Return {row: (shard, line, n_words, url)} for the requested rows (scans the TSV once)."""
    index_path = index_path or os.path.join(DATA_DIR, "doc_index_10M.tsv")
    want = set(int(r) for r in rows)
    out = {}
    mx = max(want)
    with open(index_path, "rb") as f:
        next(f)
        for ln in f:
            tab = ln.find(b"\t")
            r = int(ln[:tab])
            if r in want:
                p = ln.rstrip(b"\n").decode("utf-8", "replace").split("\t", 4)
                out[r] = (p[1], int(p[2]), int(p[3]), p[4])
            if r >= mx:
                break
    return out


def fetch_lines(shard, lines):
    """Return {line: json_obj} for the requested line numbers of one shard (streams through pigz/gzip)."""
    want = set(lines)
    mx = max(want)
    out = {}
    path = os.path.join(RAW_DIR, shard)
    try:
        proc = subprocess.Popen(["pigz", "-dc", "-p", "2", path], stdout=subprocess.PIPE, bufsize=1 << 24)
        stream = proc.stdout
    except FileNotFoundError:
        proc, stream = None, gzip.open(path, "rb")
    for i, ln in enumerate(stream):
        if i in want:
            out[i] = json.loads(ln.decode("utf-8", "replace"))
        if i >= mx:
            break
    if proc:
        proc.kill()
        proc.wait()
    else:
        stream.close()
    return out


def fetch_docs(rows, index_path=None):
    """Return {row: json_obj(text,url,timestamp)} for the given signature rows."""
    idx = load_index_rows(rows, index_path)
    by_shard = {}
    for r, (shard, line, _, _) in idx.items():
        by_shard.setdefault(shard, []).append((line, r))
    out = {}
    for shard, lst in sorted(by_shard.items()):
        got = fetch_lines(shard, [l for l, _ in lst])
        for line, r in lst:
            out[r] = got[line]
    return out, idx
