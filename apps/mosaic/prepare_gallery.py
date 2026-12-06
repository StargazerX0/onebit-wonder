#!/usr/bin/env python3
"""Download + preprocess the mosaic gallery base images.

Source: Megalith-10m (https://huggingface.co/datasets/madebyollin/megalith-10m),
a list of ~10M Flickr photo links (9,580,688 rows in 10 parquet shards
data/megalith-000{01..10}-of-00010.parquet) whose Flickr license is CC0 /
Public Domain Mark / No known copyright restrictions / US Government Work.
The link list itself is MIT.

For each selected photo we fetch Flickr's 75x75 center-cropped square thumbnail
(size suffix "_s", ~7.5 KB each) straight into memory (nothing raw is kept on disk),
convert to RGB, center-crop to square (no-op for _s), and area-downsample to 32x32
with PIL BOX + LANCZOS (two step: integer BOX reduce 75->37, then LANCZOS to 32).
Failed downloads, deleted photos (Flickr redirects to a "photo_unavailable"
placeholder) and near-constant images (max per-channel std < 4) are dropped.

Two steps (first positional argument):
  base    first run: random 1,050,000 of the 2M links of shards 1,2 (seed 0)
          -> <out>/base32.npy (951,265 rows) + base32_urls.txt
  extend  all remaining links: the other 950,000 links of shards 1,2 plus shards
          3..10, shuffled (seed 1), fetched in resumable chunks
          (<out>/chunks_full/chunk_XXXXX.npz). Every ~2M new images, and at the
          end, a consolidated snapshot is (re)written atomically:
          <out>/base32_full.npy  = base32.npy rows first, then extend chunks in
          chunk order; <out>/base32_full_urls.txt row-aligned.
          --budget-sec stops scheduling new chunks after that many seconds;
          re-running the same command resumes (finished chunks are skipped).

Usage (output directory: --out, default $BITCORE_DATA or ./data):
  python3 -I prepare_gallery.py base   --n 1050000 --shards 1,2 --procs 48
  python3 -I prepare_gallery.py extend --procs 64 --threads 8 --budget-sec 7200
Needs numpy, Pillow, requests, pyarrow.
"""
import argparse, io, os, sys, time, random, threading
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

import numpy as np

HF = "https://huggingface.co/datasets/madebyollin/megalith-10m/resolve/main/data/megalith-{:05d}-of-00010.parquet"
OUT = os.environ.get("BITCORE_DATA", "data")
ALL_SHARDS = list(range(1, 11))


def fetch_list(raw_dir, shards):
    import pyarrow.parquet as pq
    import urllib.request
    rows = []
    for s in shards:
        p = os.path.join(raw_dir, f"megalith-{s:05d}.parquet")
        if not os.path.exists(p):
            print("downloading", HF.format(s), flush=True)
            urllib.request.urlretrieve(HF.format(s), p + ".part")
            os.rename(p + ".part", p)
        f = pq.ParquetFile(p)
        for b in f.iter_batches(batch_size=200000, columns=["url", "url_source"]):
            d = b.to_pydict()
            rows.extend(zip(d["url"], d["url_source"]))
    return rows


_sess = None
THREADS = 8  # per process; total concurrency = procs * THREADS. ~2300 simultaneous
             # connections made connections from this host fail; stay <= ~500.


def _session():
    global _sess
    if _sess is None:
        import requests
        from requests.adapters import HTTPAdapter
        _sess = requests.Session()
        _sess.mount("https://", HTTPAdapter(pool_connections=8, pool_maxsize=64, max_retries=2))
        _sess.headers["User-Agent"] = "gallery-thumbnailer/1.0"
    return _sess


def to32(data):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.draft("RGB", (64, 64))
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    im = im.crop((l, t, l + s, t + s))
    if s >= 64:
        im = im.reduce(s // 32)  # integer BOX reduce (keeps >=32 px)
    im = im.resize((32, 32), Image.LANCZOS)
    a = np.asarray(im, dtype=np.uint8)
    return a


def fetch_one_stat(url):
    """Returns (array or None, status string)."""
    u = url.rsplit(".", 1)[0] + "_s.jpg"
    last = "neterr"
    for attempt in range(7):
        if attempt:
            time.sleep(min(30.0, 1.5 * 2 ** (attempt - 1)) * (0.5 + random.random()))
        try:
            r = _session().get(u, timeout=20)
        except Exception:  # connection error / timeout: back off and retry
            last = "neterr"
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = "http429" if r.status_code == 429 else "http5xx"
            continue
        if r.status_code != 200 or "unavailable" in r.url or len(r.content) < 600:
            return None, "gone"
        try:
            a = to32(r.content)
        except Exception:
            return None, "decode"
        if a.reshape(-1, 3).std(0).max() < 4.0:  # near-constant / placeholder
            return None, "const"
        return a, "ok"
    return None, last


def fetch_one(url):
    return fetch_one_stat(url)[0]


def work_chunk(args):
    idx, items, out_dir = args[:3]
    deadline = args[3] if len(args) > 3 else None
    path = os.path.join(out_dir, f"chunk_{idx:05d}.npz")
    if os.path.exists(path):
        return idx, None
    if deadline is not None and time.time() > deadline:
        return idx, "skipped"
    with ThreadPoolExecutor(THREADS) as ex:
        res = list(ex.map(fetch_one_stat, [u for u, _ in items]))
    keep = [i for i, (a, _) in enumerate(res) if a is not None]
    arr = np.stack([res[i][0] for i in keep]) if keep else np.zeros((0, 32, 32, 3), np.uint8)
    src = np.array([items[i][1] for i in keep], dtype=object)
    st = Counter(s for _, s in res)
    np.savez(path + ".tmp.npz", x=arr, src=src.astype(str),
             stat_k=np.array(list(st.keys()), dtype=str), stat_v=np.array(list(st.values())))
    os.rename(path + ".tmp.npz", path)
    return idx, dict(st)


def _init_worker(threads):
    global THREADS
    THREADS = threads


# ------------------------------------------------------------------ step: base
def run_base(a):
    raw = os.path.join(a.out, "raw"); os.makedirs(raw, exist_ok=True)
    cdir = os.path.join(a.out, "chunks"); os.makedirs(cdir, exist_ok=True)
    rows = fetch_list(raw, [int(s) for s in a.shards.split(",")])
    print("links:", len(rows), flush=True)
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    rows = rows[: a.n]
    jobs = [(i // a.chunk, rows[i:i + a.chunk], cdir) for i in range(0, len(rows), a.chunk)]
    t0 = time.time(); done = 0
    with mp.Pool(a.procs, initializer=_init_worker, initargs=(a.threads,)) as pool:
        for _ in pool.imap_unordered(work_chunk, jobs):
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} chunks  {time.time()-t0:.0f}s", flush=True)
    xs, srcs = [], []
    for j in range(len(jobs)):
        z = np.load(os.path.join(cdir, f"chunk_{j:05d}.npz"))
        xs.append(z["x"]); srcs.extend(z["src"].tolist())
    X = np.concatenate(xs)
    np.save(os.path.join(a.out, "base32.npy"), X)
    with open(os.path.join(a.out, "base32_urls.txt"), "w") as f:
        f.write("\n".join(srcs) + "\n")
    sel = np.random.default_rng(a.seed).choice(len(X), size=min(5000, len(X)), replace=False)
    np.save(a.sample or os.path.join(a.out, "base32_sample.npy"), X[np.sort(sel)])
    print("base32:", X.shape, "kept %.1f%%" % (100 * len(X) / len(rows)), flush=True)


# ---------------------------------------------------------------- step: extend
def remaining_links(raw, base_n=1050000, base_seed=0, seed=1):
    """All Megalith links not tried in the base step, shuffled with `seed`."""
    r12 = fetch_list(raw, [1, 2])
    random.Random(base_seed).shuffle(r12)          # reproduces the base selection
    rest = r12[base_n:] + fetch_list(raw, ALL_SHARDS[2:])
    random.Random(seed).shuffle(rest)
    return rest


def write_snapshot(out, cdir, nchunks, log):
    """base32.npy rows first, then all finished extend chunks in chunk order."""
    t0 = time.time()
    base = np.load(os.path.join(out, "base32.npy"), mmap_mode="r")
    with open(os.path.join(out, "base32_urls.txt")) as f:
        urls = [l for l in f.read().split("\n") if l]
    assert len(urls) == len(base)
    parts = [os.path.join(cdir, f"chunk_{j:05d}.npz") for j in range(nchunks)]
    parts = [p for p in parts if os.path.exists(p)]
    sizes = []
    for p in parts:
        with np.load(p) as z:
            sizes.append(len(z["src"]))
    N = len(base) + sum(sizes)
    tmp = os.path.join(out, "base32_full.tmp.npy")
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(N, 32, 32, 3))
    X[: len(base)] = base
    o = len(base)
    for p in parts:
        with np.load(p) as z:
            x = z["x"]; X[o:o + len(x)] = x; o += len(x)
            urls.extend(z["src"].tolist())
    assert o == N == len(urls)
    X.flush(); del X
    tmpu = os.path.join(out, "base32_full_urls.tmp.txt")
    with open(tmpu, "w") as f:
        f.write("\n".join(urls) + "\n")
    os.rename(tmp, os.path.join(out, "base32_full.npy"))
    os.rename(tmpu, os.path.join(out, "base32_full_urls.txt"))
    log(f"SNAPSHOT base32_full.npy N={N} ({len(parts)} extend chunks) written in {time.time()-t0:.0f}s")
    return N


def run_extend(a):
    raw = os.path.join(a.out, "raw"); os.makedirs(raw, exist_ok=True)
    cdir = os.path.join(a.out, "chunks_full"); os.makedirs(cdir, exist_ok=True)
    logf = open(a.log or os.path.join(a.out, "gallery_full.log"), "a")

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    rows = remaining_links(raw)
    jobs_all = [(i // a.chunk, rows[i:i + a.chunk], cdir) for i in range(0, len(rows), a.chunk)]
    nchunks = len(jobs_all)
    have = {j for j in range(nchunks) if os.path.exists(os.path.join(cdir, f"chunk_{j:05d}.npz"))}
    t0 = time.time()
    deadline = t0 + a.budget_sec if a.budget_sec > 0 else None
    jobs = [j + (deadline,) for j in jobs_all if j[0] not in have]
    base_n = len(np.load(os.path.join(a.out, "base32.npy"), mmap_mode="r"))
    prev_imgs = 0
    for j in have:
        with np.load(os.path.join(cdir, f"chunk_{j:05d}.npz")) as z:
            prev_imgs += len(z["src"])
    log(f"extend: {len(rows)} remaining links, {nchunks} chunks of {a.chunk}; {len(have)} chunks already done "
        f"({prev_imgs} imgs); concurrency {a.procs}x{a.threads}={a.procs*a.threads}; budget {a.budget_sec}s")
    del rows

    stats = Counter(); links = 0; imgs = 0; done = 0; skipped = 0
    snap_every = a.snapshot_every
    next_snap = (((base_n + prev_imgs) // snap_every) + 1) * snap_every
    snap_thread = None
    last_log = 0
    with mp.Pool(a.procs, initializer=_init_worker, initargs=(a.threads,)) as pool:
        for idx, st in pool.imap_unordered(work_chunk, jobs):
            if st == "skipped":
                skipped += 1; continue
            if st is None:
                continue
            done += 1
            n = sum(st.values()); links += n; imgs += st.get("ok", 0); stats.update(st)
            el = time.time() - t0
            total = base_n + prev_imgs + imgs
            if time.time() - last_log > 60 or done == len(jobs):
                last_log = time.time()
                rate = links / el
                left = len(jobs) - done - skipped
                eta = left * a.chunk / max(rate, 1e-9)
                fr = {k: f"{100*v/links:.1f}%" for k, v in sorted(stats.items())}
                log(f"chunks {done}/{len(jobs)} | links {links} ({rate:.0f}/s) | new imgs {imgs} "
                    f"({imgs/el:.0f}/s, kept {100*imgs/max(links,1):.1f}%) | total N {total} | "
                    f"elapsed {el/60:.1f}min | ETA all {eta/60:.0f}min | {fr}")
            if total >= next_snap and (snap_thread is None or not snap_thread.is_alive()):
                next_snap = (total // snap_every + 1) * snap_every
                snap_thread = threading.Thread(target=write_snapshot, args=(a.out, cdir, nchunks, log))
                snap_thread.start()
    if snap_thread is not None:
        snap_thread.join()
    el = time.time() - t0
    log(f"extend stopped after {el/60:.1f}min: {done} chunks this run, {skipped} skipped (budget), "
        f"links {links}, new imgs {imgs}, stats {dict(stats)}")
    N = write_snapshot(a.out, cdir, nchunks, log)
    left = sum(1 for j in range(nchunks) if not os.path.exists(os.path.join(cdir, f"chunk_{j:05d}.npz")))
    log(f"FINAL N={N}; extend chunks remaining: {left}/{nchunks}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="base", choices=["base", "extend"])
    ap.add_argument("--n", type=int, default=1050000, help="base: number of links to try")
    ap.add_argument("--shards", default="1,2", help="base: shards to sample from")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--threads", type=int, default=8, help="threads per process")
    ap.add_argument("--chunk", type=int, default=None, help="links per chunk (base 2000, extend 5000)")
    ap.add_argument("--sample", default=None, help="base: random 5000-image subset (default <out>/base32_sample.npy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-sec", type=float, default=0, help="extend: stop scheduling after this (0=none)")
    ap.add_argument("--snapshot-every", type=int, default=2000000)
    ap.add_argument("--log", default=None, help="extend: progress log (default <out>/gallery_full.log)")
    a = ap.parse_args()
    if a.step == "base":
        a.chunk = a.chunk or 2000
        run_base(a)
    else:
        a.chunk = a.chunk or 5000
        run_extend(a)


if __name__ == "__main__":
    main()
