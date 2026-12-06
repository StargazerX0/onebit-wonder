"""Shared helpers for the dedup contact sheets (band_sheets.py, group_sheets.py). Not a CLI."""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAIR_DTYPE = np.dtype([("i", "<u4"), ("j", "<u4"), ("d", "<i4")])


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def load_pairs(path, N):
    """All pair records with both rows < N."""
    rec = np.fromfile(path, dtype=PAIR_DTYPE)
    return rec[(rec["i"] < N) & (rec["j"] < N)]


def open_images(path, N):
    """mmap the (N_total,32,32,3) uint8 npy; the file may be replaced/grown by the downloader, only rows < N are used."""
    X = np.load(path, mmap_mode="r")
    if X.ndim != 4 or X.shape[1:] != (32, 32, 3) or X.dtype != np.uint8:
        raise SystemExit(f"{path}: expected uint8 (n,32,32,3), got {X.dtype} {X.shape}")
    if X.shape[0] < N:
        raise SystemExit(f"{path} has only {X.shape[0]} rows < N={N}")
    return X


def thumb(X, row, px):
    """32x32 thumbnail of row upscaled to px x px with LANCZOS."""
    return Image.fromarray(np.ascontiguousarray(X[int(row)])).resize((px, px), Image.LANCZOS)


def load_hashes(path, N):
    h = np.fromfile(path, dtype=np.uint8, count=N * 32)
    if h.size != N * 32:
        raise SystemExit(f"{path} has fewer than N={N} hashes")
    return h.reshape(N, 32)


def hamming(h, a, b):
    return int(np.unpackbits(h[a] ^ h[b]).sum())


def read_url_lines(path, rows):
    """{row: line} for the requested rows of a row-aligned text file (reads sequentially up to max(rows))."""
    want = set(int(r) for r in rows)
    out = {}
    if not want:
        return out
    last = max(want)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for k, line in enumerate(f):
            if k in want:
                out[k] = line.rstrip("\n")
            if k >= last:
                break
    return out


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def phash_np(img):
    """numpy re-implementation of apps/dedup/phash.cpp for one uint8 (32,32,3) image -> 32 bytes (float64, so bits whose
    coefficient is within rounding of the median may differ from the C++ float32 result)."""
    g = img.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    x = np.arange(32)
    C = np.cos((2 * x[None, :] + 1) * np.arange(16)[:, None] * np.pi / 64)  # (16,32)
    d = (C @ g @ C.T).ravel()  # d[u*16+v], u = row (y) frequency
    med = np.sort(d[1:])[127]
    bits = np.zeros(256, dtype=np.uint8)
    bits[1:] = d[1:] > med
    return np.packbits(bits, bitorder="little")


def check_rows(X, h, rows, tol=4):
    """Re-hash the given image rows and compare with the hash file; returns list of (row, distance) with d > tol.
    Catches image/hash row misalignment (e.g. the images npy was re-snapshotted after hashing)."""
    bad = []
    for r in rows:
        d = int(np.unpackbits(phash_np(np.asarray(X[int(r)])) ^ h[int(r)]).sum())
        if d > tol:
            bad.append((int(r), d))
    return bad
