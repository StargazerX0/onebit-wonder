# apps/maxsim: data, licences, file formats

All large files live under one data directory, called `$M` below (for example `M=$DATA/maxsim`; the scripts default
to `$BITCORE_DATA/maxsim` with `BITCORE_DATA` defaulting to `./data`). No data, model weights or derived embeddings are
included in this repository.

## Sources and licences

| item | source | licence (quoted / as stated by the owner) |
|---|---|---|
| ColBERTv2 checkpoint `colbert-ir/colbertv2.0` | https://huggingface.co/colbert-ir/colbertv2.0 (files `model.safetensors`, `config.json`, tokenizer files, `artifact.metadata`) | model card front-matter: `license: mit` (verified 2026-12-06 via the HF API: `cardData = {'license': 'mit', ...}`) |
| MS MARCO passage ranking (`collectionandqueries.tar.gz`: `collection.tsv` 8,841,823 passages, `queries.dev.small.tsv` 6,980 queries, `qrels.dev.small.tsv` 7,437 judgements) | https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz | MS MARCO Terms and Conditions (https://microsoft.github.io/msmarco/): "The MS MARCO datasets are intended for non-commercial research purposes only to promote advancement in the field of artificial intelligence and related areas, and is made available free of charge without extending any license or other intellectual property rights. The dataset is provided "as is" without warranty and usage of the data has risks since we may not own the underlying rights in the documents. We are not be liable for any damages related to use of the dataset. ... Upon violation of any of these terms, your rights to use the dataset will end automatically." -> **non-commercial research only**; do not redistribute the derived embeddings outside that use. |
| BEIR SciFact (5,183 docs, 300 test queries) | https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip | allenai/scifact `LICENSE.md`: claims/annotations "released under CC BY 4.0"; abstracts (corpus) "part of the Semantic Scholar S2ORC dataset and are licensed under ODC-By 1.0". |
| BEIR FiQA-2018 (57,638 docs, 648 test queries) | https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip | BEIR README gives no licence; it states "It remains the user's responsibility to determine whether you as a user have permission to use the dataset". Treat as research-only. |

## What was encoded for the subset runs (`msmarco_2m`)

`msmarco_2m` = passages with pid 0 ... 1,999,999 (in pid order) **plus** the 7,011 passages judged relevant in
`qrels.dev.small.tsv` whose pid >= 2,000,000 (appended in ascending pid order) -> **N = 2,007,011 rows**.
Row r < 2,000,000 has pid r; rows >= 2,000,000 map via `docids.txt`.

The subset was used by the fixed-slot prototype `maxsim`. The full 8.84 M collection is encoded separately (variable
length, `doc_maxlen = 180`); see [Full collection](#full-collection-encmsmarco_full) at the end of this file.

Consequence: **all dev.small relevant passages are present but only 22.6 % of the distractors are**, so
absolute MS MARCO numbers (MRR@10 0.658 float) are **much higher than full-collection numbers (published
ColBERTv2 0.397) and are not comparable to the literature**. They are fine for relative comparisons
(float vs binary vs binary+rerank on the same subset) and for kernel benchmarking.

BEIR SciFact and FiQA were encoded completely (doc text = `title + " " + text`, queries = test split).

## Encoder (`colbert_enc.py`) - replicates colbert-ai preprocessing with plain transformers

* `BertModel` (weights `bert.*`) + `linear.weight` (128x768, no bias) from `model.safetensors`.
* Query: `". " + q` -> BertTokenizerFast, `padding="max_length"`, `max_length=32`, truncation; position 1
  overwritten with `[Q]` = `[unused0]` (id 1); every `[PAD]` replaced by `[MASK]` (id 103) = query
  augmentation; attention mask **not** extended to the [MASK]s (`attend_to_mask_tokens: false` in
  `artifact.metadata`); all 32 output vectors kept.
* Doc: `". " + d` -> truncation to **doc_maxlen = 128 tokens including [CLS], [D], [SEP]** (ColBERTv2's
  own setting is 180; we use 128 because the 1-bit kernel stores one document per 128-token tile);
  position 1 -> `[D]` = `[unused1]` (id 2). Output vectors of punctuation tokens (ColBERT skiplist:
  the ids of `tokenizer.encode(c, add_special_tokens=False)[0]` for every `c in string.punctuation`,
  32 ids) and of `[PAD]` are dropped; [CLS]/[D]/[SEP] are kept (as ColBERT does).
* BERT forward under fp16 autocast, projection, L2 normalisation in fp32, stored as fp16.
* Sign bits are taken from the stored fp16 vector: bit k = (v[k] > 0) (exact 0 -> bit 0).

### Encoder sanity (float exhaustive MaxSim, nDCG@10, test split)

| set | doc_maxlen | ours | published ColBERTv2 (Santhanam et al., NAACL 2022, BEIR table) |
|---|---|---|---|
| SciFact | 128 | 0.606 | - |
| SciFact | 180 | 0.646 | - |
| SciFact | 300 | **0.692** | 0.693 |
| SciFact | 512 | 0.696 | - |
| FiQA | 128 | 0.319 | - |
| FiQA | 300 | **0.358** | 0.356 |

At the published-comparable length (300) the encoder reproduces ColBERTv2 within 0.002 -> preprocessing is
right. **doc_maxlen = 128 costs ~0.09 nDCG on SciFact (long abstracts, mean 114 kept tokens/doc at 128)
and ~0.04 on FiQA**; for MS MARCO passages (mean 65.9 kept tokens) truncation at 128 affects few
passages. Full-collection quality is in [README.md](README.md) (float exhaustive MRR@10 0.3993 at doc_maxlen 180).

## Directory layout

```
$M/raw/msmarco/                  collectionandqueries.tar.gz extracted (collection.tsv, queries.dev.small.tsv, qrels.dev.small.tsv)
$M/raw/beir/{scifact,fiqa}/      BEIR zips extracted (corpus.jsonl, queries.jsonl, qrels/test.tsv)
$M/model/                        colbert-ir/colbertv2.0 files
$M/data/<corpus>/                prepare_data.py output: docs.tsv (row \t docid \t text), docids.txt,
                                 queries.tsv (qid \t text), qids.txt, qrels.tsv (qid \t docid \t rel>0)
$M/enc/<corpus>/                 encoded files (below); <corpus> in msmarco_2m, fiqa, scifact
$M/enc/msmarco_full/             full collection, variable length (last section)
$M/enc/<corpus>/results/         float_top1000*.npz, binary_top1000*.npz, ref_binary_top1000.bin
$M/enc/{scifact,fiqa}_L{180,300,512}/  sanity encodings at other doc_maxlen (emb only, no codes)
```

## File formats (all little-endian, no headers; row = document row in `docids.txt` order)

| file | shape / dtype | content |
|---|---|---|
| `doc_codes.bin` | N x 128 slots x 32 B (uint8) | slot j < ntok: 256-bit vector `[b, ~b]`, b = 128 sign bits of token j, **LSB-first: bit k at byte k//8, bit position k%8**; bytes 16..31 = bitwise NOT of bytes 0..15. Slots j >= ntok: **32 zero bytes**. popcount(q AND d) = 128 − Hamming(b_q, b_d) for real tokens, 0 for padding. Doc r starts at byte r·4096. |
| `doc_ntok.u8` | N x uint8 | kept tokens per doc (1..128; min is 3: [CLS],[D],[SEP]) |
| `doc_emb.f16` | sum(ntok) x 128 float16 | L2-normalised token vectors, doc-major, same token order as the code slots |
| `doc_off.i64` | (N+1) x int64 | token offsets into doc_emb (`off[r]..off[r+1]`), off[N] = total tokens |
| `docids.txt` | N lines | original doc id (MS MARCO pid / BEIR `_id`) of each row |
| `q_codes.bin` | N_q x 32 x 32 B | same `[b, ~b]` encoding; all 32 slots real (query augmentation) |
| `q_emb.f16` | N_q x 32 x 128 float16 | L2-normalised query token vectors |
| `qids.txt` | N_q lines | query ids in row order |
| `qrels.tsv` | text | `qid \t docid \t rel` (rel > 0 only) |
| `results/ref_binary_top1000.bin` | N_q x 1000 x (int32 row, int32 score) | exact binary MaxSim top-1000, score = Σ_{i<32} max_j popcount(q_i AND d_j) over the 128 slots (padding slots contribute 0, never win because real tokens score >= 0), sorted by (score desc, row asc). **All 6,980 queries** for msmarco_2m (and all queries for fiqa/scifact). |
| `results/float_top1000.npz` | rows int32 (N_q,1000), scores fp32 | float exhaustive MaxSim top-1000 |

Sizes (msmarco_2m): doc_codes.bin 8.22 GB, doc_emb.f16 33.85 GB, doc_off.i64 16 MB, doc_ntok.u8 2.0 MB,
q_codes.bin 7.1 MB, q_emb.f16 57 MB, ref_binary_top1000.bin 55.8 MB.
Counts: msmarco_2m N = 2,007,011 docs, 132,215,329 tokens, mean 65.88 tokens/doc, max 128;
fiqa 57,638 docs / 5,072,873 tok / mean 88.0; scifact 5,183 docs / 591,853 tok / mean 114.2.

Reading example (numpy):
```python
codes = np.memmap("doc_codes.bin", np.uint8, "r").reshape(-1, 128, 32)
ref   = np.fromfile("results/ref_binary_top1000.bin", "<i4").reshape(-1, 1000, 2)  # [...,0]=row [...,1]=score
```

## Exact commands

Run from the repository root. Software used for the measurements: Python 3.10, torch 2.5.1+cu124, transformers 4.46.3
(Triton comes with torch).

```bash
M=$DATA/maxsim; export BITCORE_DATA=$DATA
python3 -m venv venv_maxsim && venv_maxsim/bin/pip install --no-cache-dir -U pip
venv_maxsim/bin/pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
venv_maxsim/bin/pip install --no-cache-dir transformers==4.46.3 numpy safetensors pandas
PY=venv_maxsim/bin/python
# downloads: collectionandqueries.tar.gz -> $M/raw/msmarco (tar xzf), scifact.zip / fiqa.zip -> $M/raw/beir (unzip),
#            colbert-ir/colbertv2.0 files -> $M/model
$PY apps/maxsim/prepare_data.py --raw $M/raw --out $M/data
# MS MARCO subset: one shard per GPU, then merge + queries (767 s encode wall time on 4 GPUs, 823 s incl. merge)
GPUS="0 1 2 3" PY=$PY apps/maxsim/run_encode_msmarco.sh
# BEIR (1 GPU)
for c in scifact fiqa; do
  $PY apps/maxsim/encode_corpus.py --data $M/data/$c --out $M/enc/$c
  $PY apps/maxsim/encode_corpus.py --data $M/data/$c --out $M/enc/$c --merge --queries
done
# sanity encodings at other lengths: add --doc_maxlen 300 --bsize 256 and --out $M/enc/<c>_L300 (writes doc_ntok.u16, no codes)
# file checks + independent numpy popcount check of the reference (after 'baselines.py binary', see README.md)
$PY apps/maxsim/verify.py --enc $M/enc/msmarco_2m --nq 200 --ndocs 2000
```
Baseline and engine commands: see [README.md](README.md).

## Full collection: `enc/msmarco_full`

All **8,841,823** MS MARCO passages; **row i = pid i** (line i of `collection.tsv` has pid i), so there is no
`docids.txt`. Same checkpoint and the same MS MARCO terms (non-commercial research only) as above.

### doc_maxlen = 180

* The checkpoint's own `artifact.metadata` has `"doc_maxlen": 180, "query_maxlen": 32, "mask_punctuation": true,
  "attend_to_mask_tokens": false`, and colbert-ai 0.2.22 builds its config from the checkpoint's, so an MS MARCO index
  built with defaults inherits `doc_maxlen = 180` (the dataclass default in `settings.py` is 220).
* The ColBERTv2 paper states 300 tokens only for BEIR/LoTTE and gives no explicit MS MARCO value, so 180 is the
  setting of the official code and checkpoint, not a number printed in the paper. Cross-check: the total number of kept
  tokens here, 596,847,412, is within 0.2 % of the PLAID paper's Table 1 figure for MS MARCO v1 (597.9 M embeddings).
* colbert-ai tokenises `text` with `max_length = doc_maxlen - 1` and inserts `[D]` after `[CLS]`; `encode_full.py`
  tokenises `". " + text` with `max_length = doc_maxlen` and overwrites the "." with `[D]`: the same sequence of at most
  180 tokens including [CLS] [D] [SEP]. Punctuation and [PAD] vectors are dropped, [CLS]/[D]/[SEP] are kept.
* Text: the raw `collection.tsv` text (only the trailing newline stripped), as colbert-ai reads it.

### Files (little-endian, no headers)

| file | shape / dtype | content |
|---|---|---|
| `doc_ntok.u8` | N = 8,841,823 x uint8 | tokens kept per passage (3..180) |
| `doc_off.i64` | (N+1) x int64 | prefix offsets: passage p owns token rows `off[p] .. off[p+1]-1`; `off[N]` = T = 596,847,412 |
| `doc_emb.f16` | T x 128 float16 (152.79 GB) | L2-normalised token vectors (normalised in fp32, stored as fp16), in pid order, tokens in position order |
| `doc_bits.bin` | T x 16 uint8 (9.55 GB) | 128 sign bits per token: bit j = 1 iff the fp16 value of dim j > 0 (exact 0 -> 0); dim j is stored in byte j // 8, bit position j % 8 (LSB-first). The same as the first 16 bytes of a `doc_codes.bin` slot; no `~b` half, no padding |
| `q_emb.f16` | 6980 x 32 x 128 float16 | dev.small query vectors (query augmentation: all 32 are real) |
| `q_bits.bin` | 6980 x 32 x 16 uint8 | same bit convention |
| `qids.txt`, `qrels.tsv` | text | dev.small qids in row order; `qid \t pid \t rel` (7,437 judgements) |
| `tok/` | | intermediate BERT input ids; not needed after encoding |
| `results/ref_binary_top1000.bin` | 6980 x 1000 x (int32 pid, int32 score) | exact binary MaxSim top-1000: score = sum over the 32 query tokens of max_j (128 - Hamming(q_i, d_j)), ordered by score descending, pid ascending |
| `results/float_top1000.npz` | rows int32 (6980, 1000), scores fp32 | float exhaustive MaxSim (torch, fp16 GEMM) |
| `results/binary_top1000_float_scores.npy` | 6980 x 1000 fp32 | float MaxSim of every binary top-1000 candidate (gives the re-rank for any k') |
| `results/quality.json`, `results/parts/*.json` | | metrics, per-shard timing |

`maxsim2` reads `doc_ntok.u8`, `doc_bits.bin`, `q_bits.bin` and, for the re-rank, `doc_emb.f16` and `q_emb.f16`.
`gen_synth_full.py` writes a small synthetic directory in the same format.

Length statistics (kept tokens per passage): mean 67.50, minimum 3, maximum 180
(`results/maxsim_full_prep.txt`); the engine pads to 71.0 token slots per passage on average.

### Commands

```bash
export BITCORE_DATA=$DATA; E=$DATA/maxsim/enc/msmarco_full; PY=${PY:-python3}
# needs $DATA/maxsim/raw/msmarco/collection.tsv, $DATA/maxsim/model, and for the queries the prepare_data.py output
# $DATA/maxsim/data/msmarco_2m/{queries.tsv,qids.txt,qrels.tsv} (dev.small; the same for the subset and the full collection)
$PY apps/maxsim/encode_full.py tokenize --out $E --workers 160      # 50 s here (160 worker processes)
for k in 0 1 2 3 4 5; do CUDA_VISIBLE_DEVICES=$k $PY apps/maxsim/encode_full.py encode --out $E --shard $k --nshards 6 & done; wait   # 125-145 s per shard
CUDA_VISIBLE_DEVICES=0 $PY apps/maxsim/encode_full.py queries --out $E
$PY apps/maxsim/verify_full.py --nq 300 --ndocs 3000                # file checks + numpy check of the reference (after full_search.py, see README.md)
```

Checks (`verify_full.py`, output in `results/maxsim_full_prep.txt`): offsets equal the cumulative token counts; on
20,005 sampled passages the bits equal the signs of the embeddings and the vectors have unit norm; query bits equal the
signs of the query embeddings; for 300 queries all 1000 reference entries are recomputed with numpy popcount and 3,000
random passages per query never beat entry 1000.

Reference searches, baselines, PLAID and the engine runs: [README.md](README.md), "Full MS MARCO collection".
The PLAID index (22 GB) is written to `$DATA/maxsim/plaid_full/`.
