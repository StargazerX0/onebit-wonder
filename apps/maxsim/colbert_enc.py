"""Plain-transformers re-implementation of the ColBERTv2 encoder (colbert-ir/colbertv2.0).

Replicates colbert-ai's preprocessing (colbert/modeling/tokenization/*.py, colbert/modeling/colbert.py):
  * query: "[CLS] [Q] q... [SEP]" padded to query_maxlen=32; ColBERT prepends ". " and overwrites
    position 1 with [Q] (= [unused0], id 1); pad positions are replaced by [MASK] (id 103) = query
    augmentation.  attend_to_mask_tokens=False in the checkpoint -> the attention mask stays 0 on the
    [MASK] positions, but their output vectors are kept (all 32 query vectors are real).
  * doc:   "[CLS] [D] d... [SEP]", truncated to doc_maxlen tokens (incl. specials); [D] = [unused1] (id 2).
    Output vectors of punctuation tokens (ColBERT skiplist: string.punctuation, both the raw symbol
    and its wordpiece id) and of [PAD] are dropped.  [CLS]/[D]/[SEP] are kept (as in ColBERT).
  * BERT last hidden state -> Linear(768->128, no bias) -> L2-normalise.
fp16 autocast for the BERT forward (ColBERT checkpoint was trained/served with amp=True).
"""
import string
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizerFast

Q_MARKER = 1   # [unused0]
D_MARKER = 2   # [unused1]
QUERY_MAXLEN = 32


class ColBERTEncoder:
    def __init__(self, model_dir, device="cuda", doc_maxlen=128):
        self.device = torch.device(device)
        self.doc_maxlen = doc_maxlen
        self.tok = BertTokenizerFast.from_pretrained(model_dir)
        cfg = BertConfig.from_pretrained(model_dir)
        sd = load_file(f"{model_dir}/model.safetensors")
        bert_sd = {k[len("bert."):]: v for k, v in sd.items() if k.startswith("bert.")}
        self.bert = BertModel(cfg, add_pooling_layer=True)
        missing, unexpected = self.bert.load_state_dict(bert_sd, strict=False)
        assert not [m for m in missing if "position_ids" not in m], missing
        assert not [u for u in unexpected if "position_ids" not in u], unexpected
        self.bert = self.bert.to(self.device).eval()
        self.linear = sd["linear.weight"].to(self.device)  # (128, 768)
        assert self.tok.convert_ids_to_tokens([Q_MARKER, D_MARKER]) == ["[unused0]", "[unused1]"]
        self.mask_id = self.tok.mask_token_id
        self.pad_id = self.tok.pad_token_id
        # ColBERT skiplist: {symbol, tokenizer.encode(symbol, add_special_tokens=False)[0]} for punctuation
        skip = set()
        for s in string.punctuation:
            skip.add(self.tok.encode(s, add_special_tokens=False)[0])
        self.skiplist = sorted(skip)
        self.skip_t = torch.zeros(len(self.tok), dtype=torch.bool, device=self.device)
        self.skip_t[self.skiplist] = True
        self.skip_t[self.pad_id] = True

    # ---------------- tokenisation (CPU) ----------------
    def tok_queries(self, texts):
        obj = self.tok([". " + t for t in texts], padding="max_length", truncation=True,
                       max_length=QUERY_MAXLEN, return_tensors="pt")
        ids, att = obj["input_ids"], obj["attention_mask"]
        ids[:, 1] = Q_MARKER
        ids[ids == self.pad_id] = self.mask_id
        return ids, att

    def tok_docs(self, texts, maxlen=None):
        obj = self.tok([". " + t for t in texts], padding="longest", truncation="longest_first",
                       max_length=maxlen or self.doc_maxlen, return_tensors="pt")
        ids, att = obj["input_ids"], obj["attention_mask"]
        ids[:, 1] = D_MARKER
        return ids, att

    # ---------------- forward (GPU) ----------------
    @torch.inference_mode()
    def _forward(self, ids, att):
        ids = ids.to(self.device, non_blocking=True)
        att = att.to(self.device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            h = self.bert(input_ids=ids, attention_mask=att).last_hidden_state
            v = h @ self.linear.to(h.dtype).t()
        v = F.normalize(v.float(), p=2, dim=-1).half()
        return ids, v

    @torch.inference_mode()
    def encode_queries_tok(self, ids, att):
        """-> (B, 32, 128) fp16, L2-normalised."""
        _, v = self._forward(ids, att)
        return v

    @torch.inference_mode()
    def encode_docs_tok(self, ids, att):
        """-> packed fp16 (sum ntok, 128) in doc-major / position order, ntok (B,) int64, keep mask (B,L)."""
        ids, v = self._forward(ids, att)
        keep = ~self.skip_t[ids]
        return v[keep], keep.sum(1), keep

    def encode_queries(self, texts, bsize=1024):
        out = []
        for i in range(0, len(texts), bsize):
            out.append(self.encode_queries_tok(*self.tok_queries(texts[i:i + bsize])))
        return torch.cat(out)


def pack_codes(v):
    """v (..., 128) fp16 -> (..., 32) uint8 = [b, ~b], b = sign bits LSB-first (bit k at byte k//8, bit k%8)."""
    bits = (v > 0).view(*v.shape[:-1], 16, 8).to(torch.int32)
    w = 1 << torch.arange(8, device=v.device, dtype=torch.int32)
    b = (bits * w).sum(-1).to(torch.uint8)
    return torch.cat([b, 255 - b], dim=-1)
