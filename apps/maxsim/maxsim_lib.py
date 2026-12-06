"""Shared helpers: corpus loading, length-bucketed GPU layout, exhaustive float / binary MaxSim, metrics.

Layout: docs are grouped into length buckets (bucket length L >= ntok).  A doc in a bucket is stored as
L token vectors where slots j >= ntok repeat the doc's own tokens cyclically (token j % ntok).
Duplicated tokens cannot change max_j, so MaxSim is exact without any masking (zero padding would be
wrong for float, since cosine can be negative, and wrong for the ±1 representation).
"""
import math, os, time
import numpy as np
import torch

POW2_BUCKETS = (16, 32, 64, 128)


def bucket_len(nt, mode):
    if mode == "pow2":
        L2 = torch.full_like(nt, max(POW2_BUCKETS))
        for b in reversed(POW2_BUCKETS):
            L2 = torch.where(nt <= b, torch.full_like(nt, b), L2)
        return L2
    m = int(mode)  # round up to multiple of m
    return ((nt + m - 1) // m) * m


class Corpus:
    def __init__(self, d):
        self.dir = d
        self.ntok = np.fromfile(f"{d}/doc_ntok.u8", dtype=np.uint8) if os.path.exists(f"{d}/doc_ntok.u8") \
            else np.fromfile(f"{d}/doc_ntok.u16", dtype=np.uint16)
        self.off = np.fromfile(f"{d}/doc_off.i64", dtype=np.int64)
        self.N = len(self.ntok)
        self.docids = [l.rstrip("\n") for l in open(f"{d}/docids.txt")]
        self.qids = [l.rstrip("\n") for l in open(f"{d}/qids.txt")]
        self.Nq = len(self.qids)
        self.qrels = {}
        for l in open(f"{d}/qrels.tsv"):
            q, did, r = l.split("\t")
            self.qrels.setdefault(q, {})[did] = int(r)

    def emb_memmap(self):
        return np.memmap(f"{self.dir}/doc_emb.f16", dtype=np.float16, mode="r", shape=(int(self.off[-1]), 128))

    def codes_memmap(self):
        return np.memmap(f"{self.dir}/doc_codes.bin", dtype=np.uint8, mode="r", shape=(self.N, 128, 32))

    def q_emb(self):
        return np.fromfile(f"{self.dir}/q_emb.f16", dtype=np.float16).reshape(self.Nq, 32, 128)

    def q_codes(self):
        return np.fromfile(f"{self.dir}/q_codes.bin", dtype=np.uint8).reshape(self.Nq, 32, 32)


def unpack_pm1(codes_b):
    """codes (..., >=16) uint8 (first 16 bytes = b, LSB-first) -> (..., 128) fp16 in {-1,+1}."""
    b = codes_b[..., :16].to(torch.int32)
    sh = torch.arange(8, device=b.device, dtype=torch.int32)
    bits = (b.unsqueeze(-1) >> sh) & 1
    return (bits.reshape(*b.shape[:-1], 128) * 2 - 1).half()


def build_segments(C, kind, device, mode="8", chunk_docs=None):
    """Return list of segments (rows int64 [n], tensor [n, L, 128] fp16) on device.
    kind='float': from doc_emb.f16; kind='pm1': ±1 from doc_codes.bin sign bits."""
    chunk_docs = chunk_docs or (262144 if kind == "float" else 65536)
    segs = []
    emb = C.emb_memmap() if kind == "float" else None
    codes = C.codes_memmap() if kind == "pm1" else None
    for c0 in range(0, C.N, chunk_docs):
        c1 = min(C.N, c0 + chunk_docs)
        nt = torch.from_numpy(C.ntok[c0:c1].astype(np.int64)).to(device)
        if kind == "float":
            t0, t1 = int(C.off[c0]), int(C.off[c1])
            flat = torch.from_numpy(np.ascontiguousarray(emb[t0:t1])).to(device)
            loff = torch.from_numpy(C.off[c0:c1] - t0).to(device)
        else:
            cd = torch.from_numpy(np.ascontiguousarray(codes[c0:c1])).to(device)  # (n,128,32)
            flat = unpack_pm1(cd).reshape(-1, 128)                                 # slot-major
            loff = torch.arange(c1 - c0, device=device, dtype=torch.int64) * 128
        L = bucket_len(nt, mode)
        for Lb in torch.unique(L).tolist():
            sel = torch.nonzero(L == Lb).squeeze(1)
            j = torch.arange(Lb, device=device)
            idx = loff[sel, None] + (j[None, :] % nt[sel, None])
            segs.append((sel + c0, flat[idx.reshape(-1)].reshape(len(sel), Lb, 128).contiguous()))
        del flat
    torch.cuda.empty_cache()
    return segs


def merge_segments(segs):
    """Concatenate segments with equal L (fewer, larger GEMMs)."""
    by = {}
    for rows, t in segs:
        by.setdefault(t.shape[1], []).append((rows, t))
    out = []
    for L in sorted(by):
        rows = torch.cat([r for r, _ in by[L]])
        t = torch.cat([x for _, x in by[L]])
        out.append((rows, t))
        by[L] = None
    return out


class TopK:
    """Running top-k per query. Float: ties arbitrary. Int (exact): key = score*2^23 + (2^23-1-row)."""
    def __init__(self, B, k, device, exact):
        self.k, self.exact = k, exact
        if exact:
            self.keys = torch.full((B, k), -1, dtype=torch.int64, device=device)
        else:
            self.vals = torch.full((B, k), -float("inf"), device=device)
            self.rows = torch.full((B, k), -1, dtype=torch.int64, device=device)

    def push(self, scores, rows):
        """scores (B, n) float32 or int32/int64, rows (n,) int64."""
        if self.exact:
            key = scores.to(torch.int64) * (1 << 23) + ((1 << 23) - 1 - rows)[None, :]
            kk = min(self.k, key.shape[1])
            key = torch.topk(key, kk, dim=1, sorted=False).values
            allk = torch.cat([self.keys, key], 1)
            self.keys = torch.topk(allk, self.k, dim=1, sorted=False).values
        else:
            kk = min(self.k, scores.shape[1])
            v, i = torch.topk(scores, kk, dim=1, sorted=False)
            av = torch.cat([self.vals, v], 1); ar = torch.cat([self.rows, rows[i]], 1)
            v2, i2 = torch.topk(av, self.k, dim=1, sorted=False)
            self.vals, self.rows = v2, torch.gather(ar, 1, i2)

    def result(self):
        if self.exact:
            keys = torch.sort(self.keys, dim=1, descending=True).values
            score = keys >> 23
            row = (1 << 23) - 1 - (keys & ((1 << 23) - 1))
            return row, score
        v, i = torch.sort(self.vals, dim=1, descending=True)
        return torch.gather(self.rows, 1, i), v


def maxsim_scores_torch(Qb, seg, exact):
    """Qb (B,32,128) fp16; seg (n,L,128) fp16 -> (B,n) scores.  exact: ±1 path -> int32 popcount score."""
    B = Qb.shape[0]; n, L, _ = seg.shape
    S = Qb.reshape(B * 32, 128) @ seg.reshape(n * L, 128).t()          # fp16 tensor-core GEMM
    m = S.view(B * 32, n, L).amax(-1)                                     # (B*32, n)
    if exact:
        # popcount(q AND d) = (128 + dot_pm1)/2 ; dot is an exact even integer in fp16
        return (m.view(B, 32, n).to(torch.int32).sum(1) + 32 * 128) // 2
    return m.view(B, 32, n).float().sum(1)


def search(Q, segs, k=1000, qbatch=256, tok_budget=1 << 19, exact=False, scorer=None, log=None):
    """Exhaustive MaxSim of all queries Q (Nq,32,128 fp16 on device) against segments. Returns rows, scores."""
    scorer = scorer or maxsim_scores_torch
    dev = Q.device
    rows_out, sc_out = [], []
    for q0 in range(0, Q.shape[0], qbatch):
        Qb = Q[q0:q0 + qbatch]
        tk = TopK(Qb.shape[0], k, dev, exact)
        for rows, seg in segs:
            n, L, _ = seg.shape
            step = max(1, tok_budget // L)
            for s0 in range(0, n, step):
                tk.push(scorer(Qb, seg[s0:s0 + step], exact), rows[s0:s0 + step])
        r, s = tk.result()
        rows_out.append(r.cpu()); sc_out.append(s.cpu())
        if log:
            log(q0 + Qb.shape[0])
    return torch.cat(rows_out), torch.cat(sc_out)


def float_rerank(Q, cand_rows, emb_flat, off, ntok, k_out=None):
    """Exact float MaxSim rerank. Q (B,32,128) fp16 dev; cand_rows (B,k') int64 dev; emb_flat (T,128) fp16 dev;
    off/ntok int64 dev. Returns rows sorted by float score desc, and scores."""
    B, kp = cand_rows.shape
    o = off[cand_rows]; nt = ntok[cand_rows]                         # (B,k')
    j = torch.arange(128, device=Q.device)
    idx = o[..., None] + torch.minimum(j, nt[..., None] - 1)        # repeat last token = no-op for max
    D = emb_flat[idx.reshape(-1)].view(B, kp * 128, 128)
    S = torch.bmm(Q, D.transpose(1, 2))                              # (B,32,k'*128)
    sc = S.view(B, 32, kp, 128).amax(-1).float().sum(1)              # (B,k')
    v, i = torch.sort(sc, dim=1, descending=True)
    return torch.gather(cand_rows, 1, i), v


# ---------------- metrics (trec_eval conventions: linear gain nDCG, rel>0 relevant) ----------------
def evaluate(C, rows, qidx=None):
    """rows: (nq, K) int array of doc rows (ranked). Returns dict of MRR@10, nDCG@10, R@100, R@1000."""
    rows = np.asarray(rows)
    qidx = range(rows.shape[0]) if qidx is None else qidx
    mrr = ndcg = r100 = r1000 = 0.0; n = 0
    for qi, ranked in zip(qidx, rows):
        rel = C.qrels.get(C.qids[qi], {})
        rel = {d: r for d, r in rel.items() if r > 0}
        if not rel:
            continue
        n += 1
        dids = [C.docids[r] if r >= 0 else None for r in ranked]
        for i, d in enumerate(dids[:10]):
            if d in rel:
                mrr += 1.0 / (i + 1); break
        dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(dids[:10]))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        ndcg += dcg / idcg
        r100 += len(rel.keys() & set(dids[:100])) / len(rel)
        r1000 += len(rel.keys() & set(dids[:1000])) / len(rel)
    return {"MRR@10": mrr / n, "nDCG@10": ndcg / n, "R@100": r100 / n, "R@1000": r1000 / n, "n_eval": n}
