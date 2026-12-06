#!/usr/bin/env python3
"""Encode a prepared corpus (prepare_data.py layout) with ColBERTv2 into the bitcore MaxSim formats.

Doc side (one shard per process / GPU; merge with --merge):
  doc_codes.bin  N x 128 slots x 32 B   ([b, ~b], b = 128 sign bits LSB-first; unused slots all-zero)
  doc_ntok.u8    N x uint8              (u16 file doc_ntok.u16 instead when doc_maxlen > 255)
  doc_emb.f16    sum(ntok) x 128 fp16   (L2-normalised token vectors, same order as the code slots)
  doc_off.i64    N+1 int64 token offsets into doc_emb.f16
Query side (--queries):
  q_codes.bin N_q x 32 x 32 B, q_emb.f16 N_q x 32 x 128, qids.txt, qrels.tsv (copied)

Usage:
  python3 encode_corpus.py --data D --out O --shard k --nshards n     (one per GPU)
  python3 encode_corpus.py --data D --out O --merge --nshards n --queries
--model defaults to $COLBERT_MODEL, else $BITCORE_DATA/maxsim/model (BITCORE_DATA defaults to ./data):
a directory with the colbert-ir/colbertv2.0 files (model.safetensors, config.json, tokenizer files).
"""
import argparse, os, queue, shutil, threading, time
import numpy as np
import torch

from colbert_enc import ColBERTEncoder, pack_codes


def read_docs(path, lo, hi):
    texts = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i < lo:
                continue
            if i >= hi:
                break
            row, _, text = line.rstrip("\n").split("\t", 2)
            assert int(row) == i
            texts.append(text)
    return texts


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def encode_shard(a):
    torch.set_num_threads(4)
    enc = ColBERTEncoder(a.model, "cuda", doc_maxlen=a.doc_maxlen)
    n_all = count_lines(f"{a.data}/docs.tsv")
    per = (n_all + a.nshards - 1) // a.nshards
    lo, hi = a.shard * per, min(n_all, (a.shard + 1) * per)
    texts = read_docs(f"{a.data}/docs.tsv", lo, hi)
    sd = f"{a.out}/shards"; os.makedirs(sd, exist_ok=True)
    write_codes = a.doc_maxlen <= 128
    fc = open(f"{sd}/codes.{a.shard}", "wb") if write_codes else None
    fe = open(f"{sd}/emb.{a.shard}", "wb")
    nt_all = []
    t0 = time.time(); ntok_total = 0
    S = a.superchunk
    for c0 in range(0, len(texts), S):
        chunk = texts[c0:c0 + S]
        order = np.argsort([len(t) for t in chunk], kind="stable")
        batches = [order[i:i + a.bsize] for i in range(0, len(order), a.bsize)]
        q = queue.Queue(maxsize=8)

        def producer():
            for b in batches:
                q.put((b, enc.tok_docs([chunk[j] for j in b])))
            q.put(None)
        th = threading.Thread(target=producer, daemon=True); th.start()
        embs, nts, codes, idxs = [], [], [], []
        while True:
            item = q.get()
            if item is None:
                break
            b, (ids, att) = item
            ids = ids.pin_memory(); att = att.pin_memory()
            packed, ntok, keep = enc.encode_docs_tok(ids, att)
            embs.append(packed); nts.append(ntok); idxs.append(torch.as_tensor(b))
            if write_codes:
                B = ntok.shape[0]
                slot = keep.cumsum(1) - 1
                bi = torch.arange(B, device=keep.device)[:, None].expand_as(keep)[keep]
                si = slot[keep]
                cf = torch.zeros(B, 128, 32, dtype=torch.uint8, device=keep.device)
                cf[bi, si] = pack_codes(packed)
                codes.append(cf)
        th.join()
        # un-sort back to row order
        perm = torch.cat(idxs).cuda()                     # sorted position -> original index
        inv = torch.empty_like(perm); inv[perm] = torch.arange(len(perm), device=perm.device)
        nt_s = torch.cat(nts); emb_s = torch.cat(embs)
        off_s = torch.zeros(len(nt_s) + 1, dtype=torch.int64, device=nt_s.device); off_s[1:] = nt_s.cumsum(0)
        nt_o = nt_s[inv]
        start_o = off_s[:-1][inv]
        newoff = torch.zeros_like(off_s); newoff[1:] = nt_o.cumsum(0)
        T = int(newoff[-1])
        gidx = torch.repeat_interleave(start_o - newoff[:-1], nt_o, output_size=T) + torch.arange(T, device=nt_o.device)
        emb_o = emb_s[gidx]
        fe.write(emb_o.cpu().numpy().tobytes())
        if write_codes:
            fc.write(torch.cat(codes)[inv].cpu().numpy().tobytes())
        nt_all.append(nt_o.cpu().numpy())
        ntok_total += T
        el = time.time() - t0
        done = c0 + len(chunk)
        print(f"[shard {a.shard}] {done}/{len(texts)} docs  {ntok_total} tok  {el:.0f}s  {done/el:.0f} docs/s", flush=True)
    nt = np.concatenate(nt_all)
    nt.astype(np.uint16).tofile(f"{sd}/ntok.{a.shard}")
    fe.close()
    if fc: fc.close()
    with open(f"{sd}/done.{a.shard}", "w") as f:
        f.write(f"{lo} {hi} {ntok_total} {time.time()-t0:.1f}\n")


def merge(a):
    sd = f"{a.out}/shards"
    nts = [np.fromfile(f"{sd}/ntok.{k}", dtype=np.uint16) for k in range(a.nshards)]
    nt = np.concatenate(nts)
    if a.doc_maxlen <= 255:
        assert nt.max() <= 255
        nt.astype(np.uint8).tofile(f"{a.out}/doc_ntok.u8")
    else:
        nt.tofile(f"{a.out}/doc_ntok.u16")
    off = np.zeros(len(nt) + 1, dtype=np.int64); off[1:] = np.cumsum(nt)
    off.tofile(f"{a.out}/doc_off.i64")
    for name, outname in [("emb", "doc_emb.f16"), ("codes", "doc_codes.bin")]:
        if not os.path.exists(f"{sd}/{name}.0"):
            continue
        with open(f"{a.out}/{outname}", "wb") as fo:
            for k in range(a.nshards):
                with open(f"{sd}/{name}.{k}", "rb") as fi:
                    shutil.copyfileobj(fi, fo, 64 << 20)
    shutil.copy(f"{a.data}/docids.txt", f"{a.out}/docids.txt")
    assert os.path.getsize(f"{a.out}/doc_emb.f16") == off[-1] * 256
    if os.path.exists(f"{a.out}/doc_codes.bin"):
        assert os.path.getsize(f"{a.out}/doc_codes.bin") == len(nt) * 4096
    secs = [float(open(f"{sd}/done.{k}").read().split()[3]) for k in range(a.nshards)]
    print(f"merged N={len(nt)} tokens={off[-1]} mean={nt.mean():.2f} max={nt.max()} shard_secs={secs}")
    shutil.rmtree(sd)


def encode_queries(a):
    enc = ColBERTEncoder(a.model, "cuda", doc_maxlen=a.doc_maxlen)
    rows = [l.rstrip("\n").split("\t", 1) for l in open(f"{a.data}/queries.tsv")]
    qids = [r[0] for r in rows]; texts = [r[1] for r in rows]
    Q = enc.encode_queries(texts)                     # (Nq, 32, 128)
    Q.cpu().numpy().astype(np.float16).tofile(f"{a.out}/q_emb.f16")
    pack_codes(Q).cpu().numpy().tofile(f"{a.out}/q_codes.bin")
    shutil.copy(f"{a.data}/qids.txt", f"{a.out}/qids.txt")
    shutil.copy(f"{a.data}/qrels.tsv", f"{a.out}/qrels.tsv")
    print("queries", Q.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get(
        "COLBERT_MODEL", os.path.join(os.environ.get("BITCORE_DATA", "data"), "maxsim", "model")))
    ap.add_argument("--doc_maxlen", type=int, default=128)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--bsize", type=int, default=1024)
    ap.add_argument("--superchunk", type=int, default=131072)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--queries", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.merge:
        merge(a)
        if a.queries:
            encode_queries(a)
    elif a.queries and a.shard < 0:
        encode_queries(a)
    else:
        encode_shard(a)
