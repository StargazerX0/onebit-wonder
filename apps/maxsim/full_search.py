"""Exhaustive MaxSim (float or binary) over the variable-length full MS MARCO encoding (enc/msmarco_full).

  python full_search.py search --kind binary|float --impl torch|triton --shard k --nshards n [--stream]
  python full_search.py merge  --kind binary|float --nshards n      -> results/ref_binary_top1000.bin | float_top1000.npz
  python full_search.py rerank_part --shard k --nshards n           -> float scores of the binary top-1000 candidates
  python full_search.py evaluate                                    -> quality table (+ CSV rows)

Doc rows = pids.  The shard k covers rows [k*per, (k+1)*per).  Within a shard, docs are processed in chunks of
--chunk_docs; each chunk is copied to the GPU, grouped into length buckets (bucket length = ntok rounded up
to a multiple of 8, or powers of two for Triton; padding = cyclic repeat of the doc's own tokens, so the max
is exact) and scored against all queries (query batches of --qbatch).
  resident (default): all chunks of the shard are built on the GPU first (not timed), then searched (timed).
  --stream          : chunk upload + bucketing is inside the timed loop (corpus stays in host memory;
                      the only way to do the full collection on ONE GPU: 153 GB fp16 > 80 GB HBM).
Binary: ±1 fp16 vectors unpacked from doc_bits.bin; dot(±1) = 128 - 2 Ham, exact in fp16/fp32;
score = Σ_i max_j (128 - Ham) = (Σ_i max_j dot + 32*128)/2.  Exact top-k with int64 key
score*2^24 + (2^24-1-pid)  (pid < 2^24) -> order (score desc, pid asc).
"""
import argparse, json, math, os, sys, time, threading, queue
import numpy as np
import torch

ENC = os.path.join(os.environ.get("BITCORE_DATA", "data"), "maxsim", "enc", "msmarco_full")
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "maxsim_full_baselines.csv")
SH = 24
POW2 = (16, 32, 64, 128, 256)


class Data:
    def __init__(self, d):
        self.d = d
        self.ntok = np.fromfile(f"{d}/doc_ntok.u8", dtype=np.uint8)
        self.off = np.fromfile(f"{d}/doc_off.i64", dtype=np.int64)
        self.N = len(self.ntok); self.T = int(self.off[-1])
        self.qids = [l.strip() for l in open(f"{d}/qids.txt")]
        self.Nq = len(self.qids)

    def emb(self):
        return np.memmap(f"{self.d}/doc_emb.f16", dtype=np.float16, mode="r", shape=(self.T, 128))

    def bits(self):
        return np.memmap(f"{self.d}/doc_bits.bin", dtype=np.uint8, mode="r", shape=(self.T, 16))

    def q_emb(self):
        return np.fromfile(f"{self.d}/q_emb.f16", dtype=np.float16).reshape(self.Nq, 32, 128)

    def q_bits(self):
        return np.fromfile(f"{self.d}/q_bits.bin", dtype=np.uint8).reshape(self.Nq, 32, 16)

    def shard(self, k, n):
        per = (self.N + n - 1) // n
        return k * per, min(self.N, (k + 1) * per)


def unpack_pm1(b):
    """(..., 16) uint8 LSB-first sign bits -> (..., 128) fp16 ±1."""
    b = b.to(torch.int32)
    sh = torch.arange(8, device=b.device, dtype=torch.int32)
    bits = (b.unsqueeze(-1) >> sh) & 1
    return (bits.reshape(*b.shape[:-1], 128) * 2 - 1).half()


def bucket_len(nt, mode):
    if mode == "pow2":
        L = torch.full_like(nt, POW2[-1])
        for b in reversed(POW2):
            L = torch.where(nt <= b, torch.full_like(nt, b), L)
        return L
    m = int(mode)
    return ((nt + m - 1) // m) * m


def host_chunks(D, kind, lo, hi, chunk_docs):
    """Yield (c0, c1, pinned host tensor of the chunk's tokens) with a prefetch thread."""
    src = D.emb() if kind == "float" else D.bits()
    q = queue.Queue(maxsize=2)

    def prod():
        for c0 in range(lo, hi, chunk_docs):
            c1 = min(hi, c0 + chunk_docs)
            a = np.ascontiguousarray(src[D.off[c0]:D.off[c1]])
            q.put((c0, c1, torch.from_numpy(a).pin_memory()))
        q.put(None)
    th = threading.Thread(target=prod, daemon=True); th.start()
    while True:
        it = q.get()
        if it is None:
            break
        yield it
    th.join()


def build_chunk(D, kind, c0, c1, host, dev, mode):
    flat = host.to(dev, non_blocking=True)
    if kind == "binary":
        flat = unpack_pm1(flat)
    nt = torch.from_numpy(D.ntok[c0:c1].astype(np.int64)).to(dev)
    loff = torch.from_numpy(D.off[c0:c1] - D.off[c0]).to(dev)
    L = bucket_len(nt, mode)
    segs = []
    for Lb in torch.unique(L).tolist():
        sel = torch.nonzero(L == Lb).squeeze(1)
        j = torch.arange(Lb, device=dev)
        idx = loff[sel, None] + (j[None, :] % nt[sel, None])
        segs.append((sel + c0, flat[idx.reshape(-1)].reshape(len(sel), Lb, 128)))
    return segs


def scores_torch(Qb, seg, exact):
    B = Qb.shape[0]; n, L, _ = seg.shape
    S = Qb.reshape(B * 32, 128) @ seg.reshape(n * L, 128).t()
    m = S.view(B * 32, n, L).amax(-1)
    if exact:
        return (m.view(B, 32, n).to(torch.int32).sum(1) + 32 * 128) // 2
    return m.view(B, 32, n).float().sum(1)


def scores_triton(Qb, seg, exact):
    from maxsim_triton import maxsim_scores_triton
    L = seg.shape[1]
    if L > 128:   # 256 bucket: one doc per 256-token tile, smaller query tile
        return maxsim_scores_triton(Qb, seg, exact, BLOCK_N=256, BLOCK_M=128, TILES=4, num_stages=1)
    return maxsim_scores_triton(Qb, seg, exact)


class TopK:
    def __init__(self, B, k, dev, exact):
        self.k, self.exact = k, exact
        if exact:
            self.keys = torch.full((B, k), -1, dtype=torch.int64, device=dev)
        else:
            self.vals = torch.full((B, k), -float("inf"), device=dev)
            self.rows = torch.full((B, k), -1, dtype=torch.int64, device=dev)

    def push(self, sc, rows):
        if self.exact:
            key = sc.to(torch.int64) * (1 << SH) + ((1 << SH) - 1 - rows)[None, :]
            if key.shape[1] > self.k:
                key = torch.topk(key, self.k, dim=1, sorted=False).values
            self.keys = torch.topk(torch.cat([self.keys, key], 1), self.k, dim=1, sorted=False).values
        else:
            if sc.shape[1] > self.k:
                v, i = torch.topk(sc, self.k, dim=1, sorted=False); r = rows[i]
            else:
                v, r = sc, rows[None, :].expand_as(sc)
            av = torch.cat([self.vals, v], 1); ar = torch.cat([self.rows, r], 1)
            v2, i2 = torch.topk(av, self.k, dim=1, sorted=False)
            self.vals, self.rows = v2, torch.gather(ar, 1, i2)

    def result(self):
        if self.exact:
            keys = torch.sort(self.keys, dim=1, descending=True).values
            return (1 << SH) - 1 - (keys & ((1 << SH) - 1)), keys >> SH
        v, i = torch.sort(self.vals, dim=1, descending=True)
        return torch.gather(self.rows, 1, i), v


def search(a):
    D = Data(a.enc); dev = torch.device("cuda")
    lo, hi = D.shard(a.shard, a.nshards)
    exact = a.kind == "binary"
    mode = "pow2" if a.impl == "triton" else a.bucket
    scorer = scores_triton if a.impl == "triton" else scores_torch
    nq = min(a.nq or D.Nq, D.Nq)
    Q = torch.from_numpy(D.q_emb()[:nq]).to(dev) if not exact else unpack_pm1(torch.from_numpy(D.q_bits()[:nq]).to(dev))
    qb = [(q0, min(nq, q0 + a.qbatch)) for q0 in range(0, nq, a.qbatch)]
    tks = [TopK(q1 - q0, a.k, dev, exact) for q0, q1 in qb]

    def run_chunk(segs):
        for (q0, q1), tk in zip(qb, tks):
            Qb = Q[q0:q1]
            for rows, seg in segs:
                n, L, _ = seg.shape
                step = max(1, a.tok_budget // L)
                for s0 in range(0, n, step):
                    tk.push(scorer(Qb, seg[s0:s0 + step], exact), rows[s0:s0 + step])

    # warm-up on a small chunk (compilation / cuBLAS heuristics), not timed, result discarded
    wsegs = build_chunk(D, a.kind, lo, lo + 20000, next(host_chunks(D, a.kind, lo, lo + 20000, 20000))[2], dev, mode)
    saved = tks; tks = [TopK(q1 - q0, a.k, dev, exact) for q0, q1 in qb[:1]]
    qb_s = qb; qb = qb[:1]; run_chunk(wsegs); qb = qb_s; tks = saved
    del wsegs; torch.cuda.synchronize()
    info = {"kind": a.kind, "impl": a.impl, "shard": a.shard, "nshards": a.nshards, "lo": lo, "hi": hi,
            "nq": nq, "qbatch": a.qbatch, "stream": a.stream, "bucket": mode, "chunk_docs": a.chunk_docs,
            "gpu": torch.cuda.get_device_name(0), "load_start": os.getloadavg()[0]}
    t0 = time.time(); padded = 0
    if a.stream:
        for c0, c1, host in host_chunks(D, a.kind, lo, hi, a.chunk_docs):
            segs = build_chunk(D, a.kind, c0, c1, host, dev, mode)
            padded += sum(s.shape[0] * s.shape[1] for _, s in segs)
            run_chunk(segs); del segs
            print(f"  chunk {c1-lo}/{hi-lo} docs {time.time()-t0:.1f}s", flush=True)
        torch.cuda.synchronize(); info["build_s"] = None
    else:
        allsegs = []
        for c0, c1, host in host_chunks(D, a.kind, lo, hi, a.chunk_docs):
            allsegs += build_chunk(D, a.kind, c0, c1, host, dev, mode)
        torch.cuda.synchronize()
        info["build_s"] = time.time() - t0
        padded = sum(s.shape[0] * s.shape[1] for _, s in allsegs)
        print(f"built shard in {info['build_s']:.1f}s, padded tokens {padded} "
              f"({padded/(D.off[hi]-D.off[lo]):.3f}x), {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
        t0 = time.time()
        run_chunk(allsegs)
        torch.cuda.synchronize()
    el = time.time() - t0
    info.update(search_s=el, qps=nq / el, padded_tokens=padded, real_tokens=int(D.off[hi] - D.off[lo]),
                load_end=os.getloadavg()[0], peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30)
    rows, sc = [], []
    for tk in tks:
        r, s = tk.result(); rows.append(r.cpu()); sc.append(s.cpu())
    rows = torch.cat(rows).numpy().astype(np.int32); sc = torch.cat(sc).numpy()
    pd = f"{a.enc}/results/parts"; os.makedirs(pd, exist_ok=True)
    tag = f"{a.kind}_{a.impl}{a.tag}_{a.shard}of{a.nshards}"
    np.savez(f"{pd}/{tag}.npz", rows=rows, scores=sc)
    json.dump(info, open(f"{pd}/{tag}.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


def merge(a):
    rd = f"{a.enc}/results"; pd = f"{rd}/parts"
    parts = [np.load(f"{pd}/{a.kind}_{a.impl}{a.tag}_{k}of{a.nshards}.npz") for k in range(a.nshards)]
    rows = np.concatenate([p["rows"] for p in parts], 1).astype(np.int64)
    sc = np.concatenate([p["scores"] for p in parts], 1)
    if a.kind == "binary":
        key = sc.astype(np.int64) * (1 << SH) + ((1 << SH) - 1 - rows)
        o = np.argsort(-key, axis=1, kind="stable")[:, :a.k]
    else:
        o = np.argsort(-sc, axis=1, kind="stable")[:, :a.k]
    r = np.take_along_axis(rows, o, 1).astype(np.int32); s = np.take_along_axis(sc, o, 1)
    infos = [json.load(open(f"{pd}/{a.kind}_{a.impl}{a.tag}_{k}of{a.nshards}.json")) for k in range(a.nshards)]
    print("max shard search s:", max(i["search_s"] for i in infos))
    if a.kind == "binary":
        np.stack([r, s.astype(np.int32)], -1).astype("<i4").tofile(f"{rd}/ref_binary_top{a.k}{a.tag}.bin")
        np.savez(f"{rd}/binary_top{a.k}{a.tag}.npz", rows=r, scores=s.astype(np.int32))
    else:
        np.savez(f"{rd}/float_top{a.k}{a.tag}.npz", rows=r, scores=s.astype(np.float32))
    print("merged", r.shape)


def rerank_part(a):
    """Float MaxSim of every (query, binary top-1000 candidate) whose pid lies in this shard."""
    D = Data(a.enc); dev = torch.device("cuda")
    lo, hi = D.shard(a.shard, a.nshards)
    z = np.load(f"{a.enc}/results/binary_top1000.npz")
    cand = torch.from_numpy(z["rows"].astype(np.int64)).to(dev)
    nq = cand.shape[0]
    t0l, t1l = int(D.off[lo]), int(D.off[hi])
    emb = torch.from_numpy(np.ascontiguousarray(D.emb()[t0l:t1l])).to(dev)
    off = torch.from_numpy(D.off[lo:hi + 1] - t0l).to(dev)
    nt = torch.from_numpy(D.ntok[lo:hi].astype(np.int64)).to(dev)
    Q = torch.from_numpy(D.q_emb()[:nq]).to(dev)
    out = torch.full((nq, cand.shape[1]), float("nan"), device=dev)
    LMAX = int(D.ntok.max())
    j = torch.arange(LMAX, device=dev)
    bs = 16
    t0 = time.time()
    for q0 in range(0, nq, bs):
        c = cand[q0:q0 + bs]
        inside = (c >= lo) & (c < hi)
        lc = torch.where(inside, c - lo, torch.zeros_like(c))
        o = off[lc]; n = nt[lc]
        idx = o[..., None] + torch.minimum(j, n[..., None] - 1)
        Dm = emb[idx.reshape(-1)].view(c.shape[0], -1, 128)
        S = torch.bmm(Q[q0:q0 + bs], Dm.transpose(1, 2))
        sc = S.view(c.shape[0], 32, c.shape[1], LMAX).amax(-1).float().sum(1)
        out[q0:q0 + bs] = torch.where(inside, sc, out[q0:q0 + bs])
    torch.cuda.synchronize()
    pd = f"{a.enc}/results/parts"; os.makedirs(pd, exist_ok=True)
    np.save(f"{pd}/rerank_{a.shard}of{a.nshards}.npy", out.cpu().numpy())
    print(f"rerank part {a.shard}: {time.time()-t0:.1f}s")


# ---------------- evaluation ----------------
def load_qrels(d, qids):
    rel = {}
    for l in open(f"{d}/qrels.tsv"):
        q, p, r = l.split("\t")
        if int(r) > 0:
            rel.setdefault(q, set()).add(int(p))
    return [rel.get(q, set()) for q in qids]


def metrics(ranked, rels, kp=None):
    """ranked (nq, K) pids. MRR@10, R@50/100/1000 (recall = |rel ∩ top-k| / |rel|, trec_eval style)."""
    out = {"MRR@10": 0.0, "R@50": 0.0, "R@100": 0.0, "R@1000": 0.0}; n = 0
    for r, rel in zip(ranked, rels):
        if not rel:
            continue
        n += 1
        r = r.tolist()
        for i, p in enumerate(r[:10]):
            if p in rel:
                out["MRR@10"] += 1 / (i + 1); break
        for k in (50, 100, 1000):
            out[f"R@{k}"] += len(rel & set(r[:k])) / len(rel)
    return {k: v / n for k, v in out.items()} | {"n_eval": n}


def evaluate(a):
    D = Data(a.enc); rels = load_qrels(a.enc, D.qids); rd = f"{a.enc}/results"
    res = {}
    f = np.load(f"{rd}/float_top1000.npz"); res["float exhaustive"] = metrics(f["rows"], rels)
    b = np.load(f"{rd}/binary_top1000.npz"); res["binary exhaustive"] = metrics(b["rows"], rels)
    nsh = a.nshards
    parts = [np.load(f"{rd}/parts/rerank_{k}of{nsh}.npy") for k in range(nsh)]
    fs = parts[0].copy()
    for p in parts[1:]:
        fs = np.where(np.isnan(fs), p, fs)
    assert not np.isnan(fs).any()
    np.save(f"{rd}/binary_top1000_float_scores.npy", fs.astype(np.float32))
    for kp in (10, 20, 50, 100, 200, 500, 1000):
        rows = b["rows"][:, :kp]; s = fs[:, :kp]
        o = np.argsort(-s, axis=1, kind="stable")
        res[f"binary top-{kp} -> float rerank"] = metrics(np.take_along_axis(rows, o, 1), rels)
    # overlap of binary exhaustive top-1000 with float exhaustive top-1000 / top-10
    ov = np.mean([len(set(x[:10]) & set(y)) / 10 for x, y in zip(f["rows"], b["rows"])])
    res["_float_top10_in_binary_top1000"] = ov
    for k, v in res.items():
        print(f"{k:40s} {v}")
    json.dump(res, open(f"{rd}/quality.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["search", "merge", "rerank_part", "evaluate"])
    ap.add_argument("--enc", default=ENC)
    ap.add_argument("--kind", default="binary", choices=["binary", "float"])
    ap.add_argument("--impl", default="torch", choices=["torch", "triton"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--nq", type=int, default=0)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--qbatch", type=int, default=256)
    ap.add_argument("--tok_budget", type=int, default=1 << 19)
    ap.add_argument("--chunk_docs", type=int, default=262144)
    ap.add_argument("--bucket", default="8")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    {"search": search, "merge": merge, "rerank_part": rerank_part, "evaluate": evaluate}[a.mode](a)
