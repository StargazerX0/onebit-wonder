"""Encode the FULL MS MARCO passage collection (8,841,823 passages, row i = pid i) with ColBERTv2 into
variable-length (unpadded) files.  Three phases:

  tokenize : CPU only, many worker processes.  collection.tsv -> $OUT/tok/ids.u16 (flat token ids, no
             padding) + tok/len.u8 (tokens incl. [CLS] [D] [SEP], <= doc_maxlen) + doc_ntok.u8 (tokens kept
             after punctuation masking; computable from the ids alone) + doc_off.i64 (N+1 prefix offsets).
             Then preallocates doc_emb.f16 (T x 128 fp16) and doc_bits.bin (T x 16 B).
  encode   : one process per GPU, contiguous pid range; BERT forward on length-sorted batches, writes its
             tokens straight to their final offsets (os.pwrite) -> no merge copy.
  queries  : dev.small queries -> q_emb.f16, q_bits.bin, qids.txt, qrels.tsv.

Token preprocessing is identical to colbert_enc.py (". " + text, position 1 := [D], truncation to
doc_maxlen tokens incl. specials, punctuation skiplist + [PAD] dropped, [CLS]/[D]/[SEP] kept).
Bits: bit j of a token = (fp16 value of dim j > 0), stored LSB-first: byte j//8, bit position j%8.
"""
import argparse, os, sys, time, threading, queue
import numpy as np

ROOT = os.path.join(os.environ.get("BITCORE_DATA", "data"), "maxsim")
COLL = os.path.join(ROOT, "raw", "msmarco", "collection.tsv")
MODEL = os.environ.get("COLBERT_MODEL", os.path.join(ROOT, "model"))
N_DOCS = 8841823

_TEXTS = None
_TOK = None


def _init_worker(model, maxlen):
    global _TOK, _MAXLEN
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import BertTokenizerFast
    _TOK = BertTokenizerFast.from_pretrained(model)
    _MAXLEN = maxlen


def _tok_chunk(args):
    lo, hi = args
    obj = _TOK([". " + t for t in _TEXTS[lo:hi]], padding=False, truncation="longest_first",
               max_length=_MAXLEN, return_attention_mask=False, return_token_type_ids=False)
    ids = obj["input_ids"]
    lens = np.fromiter((len(x) for x in ids), dtype=np.uint8, count=len(ids))
    flat = np.fromiter((t for x in ids for t in x), dtype=np.uint16, count=int(lens.sum(dtype=np.int64)))
    return lo, flat, lens


def skiplist_mask(model):
    import string
    from transformers import BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(model)
    skip = np.zeros(len(tok), dtype=bool)
    for s in string.punctuation:
        skip[tok.encode(s, add_special_tokens=False)[0]] = True
    skip[tok.pad_token_id] = True
    return skip


def tokenize(a):
    global _TEXTS
    import multiprocessing as mp
    t0 = time.time()
    texts = []
    with open(COLL) as f:
        for i, line in enumerate(f):
            pid, text = line.rstrip("\n").split("\t", 1)
            assert int(pid) == i
            texts.append(text)
    assert len(texts) == N_DOCS, len(texts)
    _TEXTS = texts
    print(f"read {len(texts)} passages in {time.time()-t0:.1f}s", flush=True)
    td = f"{a.out}/tok"; os.makedirs(td, exist_ok=True)
    CH = 20000
    chunks = [(lo, min(len(texts), lo + CH)) for lo in range(0, len(texts), CH)]
    lens_all = np.zeros(len(texts), dtype=np.uint8)
    t1 = time.time()
    ctx = mp.get_context("fork")
    with open(f"{td}/ids.u16", "wb") as fids, ctx.Pool(a.workers, initializer=_init_worker,
                                                         initargs=(a.model, a.doc_maxlen)) as pool:
        for n, (lo, flat, lens) in enumerate(pool.imap(_tok_chunk, chunks, chunksize=1)):
            fids.write(flat.tobytes()); lens_all[lo:lo + len(lens)] = lens
            if n % 50 == 0:
                print(f"  tokenized {lo+len(lens)} docs {time.time()-t1:.1f}s", flush=True)
    lens_all.tofile(f"{td}/len.u8")
    print(f"tokenize: {time.time()-t1:.1f}s with {a.workers} workers", flush=True)
    ids = np.fromfile(f"{td}/ids.u16", dtype=np.uint16)
    loff = np.zeros(len(lens_all) + 1, dtype=np.int64); loff[1:] = np.cumsum(lens_all, dtype=np.int64)
    assert loff[-1] == len(ids)
    loff.tofile(f"{td}/len_off.i64")
    assert lens_all.min() >= 3
    assert np.all(ids[loff[:-1] + 1] == 1012)   # the "." of ". " + text, replaced by [D] below
    ids[loff[:-1] + 1] = 2                       # [D] = [unused1]
    ids.tofile(f"{td}/ids.u16")
    skip = skiplist_mask(a.model)
    keep = ~skip[ids]
    ck = np.zeros(len(ids) + 1, dtype=np.int64); ck[1:] = np.cumsum(keep, dtype=np.int64)
    ntok = (ck[loff[1:]] - ck[loff[:-1]]).astype(np.int64)
    assert ntok.min() >= 3 and ntok.max() <= 255
    ntok.astype(np.uint8).tofile(f"{a.out}/doc_ntok.u8")
    off = np.zeros(len(ntok) + 1, dtype=np.int64); off[1:] = np.cumsum(ntok)
    off.tofile(f"{a.out}/doc_off.i64")
    T = int(off[-1])
    for name, per in [("doc_emb.f16", 256), ("doc_bits.bin", 16)]:
        with open(f"{a.out}/{name}", "wb") as f:
            f.truncate(T * per)
    print(f"N={len(ntok)} total_tokens(kept)={T} mean={ntok.mean():.3f} max={ntok.max()} "
          f"input tokens={len(ids)} total {time.time()-t0:.1f}s", flush=True)


def pwrite_all(fd, buf, pos):
    """os.pwrite writes at most 0x7ffff000 bytes per call on Linux -> loop until everything is written."""
    mv = memoryview(buf)
    while len(mv):
        n = os.pwrite(fd, mv, pos)
        mv = mv[n:]; pos += n


def encode(a):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from colbert_enc import ColBERTEncoder, D_MARKER
    torch.set_num_threads(4)
    enc = ColBERTEncoder(a.model, "cuda", doc_maxlen=a.doc_maxlen)
    td = f"{a.out}/tok"
    lens = np.fromfile(f"{td}/len.u8", dtype=np.uint8)
    loff = np.fromfile(f"{td}/len_off.i64", dtype=np.int64)
    ids_all = np.memmap(f"{td}/ids.u16", dtype=np.uint16, mode="r")
    off = np.fromfile(f"{a.out}/doc_off.i64", dtype=np.int64)
    ntok_ref = np.fromfile(f"{a.out}/doc_ntok.u8", dtype=np.uint8)
    N = len(lens)
    per = (N + a.nshards - 1) // a.nshards
    lo, hi = a.shard * per, min(N, (a.shard + 1) * per)
    fe = os.open(f"{a.out}/doc_emb.f16", os.O_WRONLY)
    fb = os.open(f"{a.out}/doc_bits.bin", os.O_WRONLY)
    w8 = (1 << torch.arange(8, device="cuda", dtype=torch.int32))
    t0 = time.time(); done_tok = 0
    S = a.superchunk
    pad = enc.pad_id
    for c0 in range(lo, hi, S):
        c1 = min(hi, c0 + S)
        L = lens[c0:c1].astype(np.int64)
        ids_c = np.asarray(ids_all[loff[c0]:loff[c1]]).astype(np.int64)
        lo_c = loff[c0:c1] - loff[c0]
        order = np.argsort(L, kind="stable")
        batches = []
        i = 0
        while i < len(order):           # token-budget batches over length-sorted docs
            j = i
            while j < len(order) and (j - i + 1) * L[order[j]] <= a.tok_budget and j - i < a.bsize:
                j += 1
            batches.append(order[i:j]); i = j

        qu = queue.Queue(maxsize=6)

        def producer():
            for b in batches:
                ml = int(L[b].max())
                arr = np.full((len(b), ml), pad, dtype=np.int64)
                att = np.zeros((len(b), ml), dtype=np.int64)
                for r, d in enumerate(b):
                    n = L[d]; arr[r, :n] = ids_c[lo_c[d]:lo_c[d] + n]; att[r, :n] = 1
                arr[:, 1] = D_MARKER
                qu.put((b, torch.from_numpy(arr).pin_memory(), torch.from_numpy(att).pin_memory()))
            qu.put(None)
        th = threading.Thread(target=producer, daemon=True); th.start()
        embs, nts, idxs = [], [], []
        while True:
            it = qu.get()
            if it is None:
                break
            b, ids, att = it
            packed, ntok, keep = enc.encode_docs_tok(ids, att)
            embs.append(packed); nts.append(ntok); idxs.append(torch.as_tensor(b))
        th.join()
        perm = torch.cat(idxs).cuda()
        inv = torch.empty_like(perm); inv[perm] = torch.arange(len(perm), device=perm.device)
        nt_s = torch.cat(nts); emb_s = torch.cat(embs)
        off_s = torch.zeros(len(nt_s) + 1, dtype=torch.int64, device=nt_s.device); off_s[1:] = nt_s.cumsum(0)
        nt_o = nt_s[inv]
        assert np.array_equal(nt_o.cpu().numpy(), ntok_ref[c0:c1].astype(np.int64)), "ntok mismatch"
        start_o = off_s[:-1][inv]
        newoff = torch.zeros_like(off_s); newoff[1:] = nt_o.cumsum(0)
        T = int(newoff[-1])
        assert T == off[c1] - off[c0]
        gidx = torch.repeat_interleave(start_o - newoff[:-1], nt_o, output_size=T) + torch.arange(T, device=nt_o.device)
        emb_o = emb_s[gidx]
        del emb_s
        bits = ((emb_o > 0).view(T, 16, 8).to(torch.int32) * w8).sum(-1).to(torch.uint8)
        eb = emb_o.cpu().numpy().tobytes(); bb = bits.cpu().numpy().tobytes()
        pwrite_all(fe, eb, int(off[c0]) * 256)
        if not a.only_emb:
            pwrite_all(fb, bb, int(off[c0]) * 16)
        done_tok += T
        el = time.time() - t0
        print(f"[shard {a.shard}] {c1-lo}/{hi-lo} docs {done_tok} tok {el:.0f}s {(c1-lo)/el:.0f} docs/s", flush=True)
    os.fsync(fe); os.fsync(fb); os.close(fe); os.close(fb)
    with open(f"{a.out}/shard_done.{a.shard}", "w") as f:
        f.write(f"{lo} {hi} {done_tok} {time.time()-t0:.1f}\n")


def queries(a):
    import torch, shutil
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from colbert_enc import ColBERTEncoder, pack_codes
    enc = ColBERTEncoder(a.model, "cuda", doc_maxlen=a.doc_maxlen)
    rows = [l.rstrip("\n").split("\t", 1) for l in open(f"{a.data}/queries.tsv")]
    qids = [r[0] for r in rows]; texts = [r[1] for r in rows]
    Q = enc.encode_queries(texts)
    Q.cpu().numpy().astype(np.float16).tofile(f"{a.out}/q_emb.f16")
    pack_codes(Q)[..., :16].contiguous().cpu().numpy().tofile(f"{a.out}/q_bits.bin")
    shutil.copy(f"{a.data}/qids.txt", f"{a.out}/qids.txt")
    shutil.copy(f"{a.data}/qrels.tsv", f"{a.out}/qrels.tsv")
    print("queries", tuple(Q.shape))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tokenize", "encode", "queries"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "msmarco_2m"),
                    help="for queries: queries.tsv/qids.txt/qrels.tsv (dev.small, identical for subset and full)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--doc_maxlen", type=int, default=180)
    ap.add_argument("--workers", type=int, default=160)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--bsize", type=int, default=2048)
    ap.add_argument("--tok_budget", type=int, default=160000)
    ap.add_argument("--only_emb", action="store_true", help="rewrite doc_emb.f16 only")
    ap.add_argument("--superchunk", type=int, default=262144)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"tokenize": tokenize, "encode": encode, "queries": queries}[a.mode](a)
