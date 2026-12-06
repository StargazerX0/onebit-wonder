# Data for experiments/textdedup: C4 English, first 10,000,000 documents

## Source and licence

* Dataset: **C4, `en` variant** — Hugging Face `allenai/c4`, files `en/c4-train.XXXXX-of-01024.json.gz`
  (JSON lines with `text`, `timestamp`, `url`). URL pattern:
  `https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.XXXXX-of-01024.json.gz`.
  `download_c4.sh` fetches the shards used here.
* Download date: **2026-12-06**. `download_c4.sh` saves the dataset card as `raw/README_c4_card.md` and the
  checksums as `raw/SHA256SUMS`.
* Licence: the dataset card says (metadata: `license: odc-by`), section "Licensing Information":
  > We are releasing this dataset under the terms of [ODC-BY](https://opendatacommons.org/licenses/by/1-0/).
  > By using this, you are also bound by the [Common Crawl terms of use](https://commoncrawl.org/terms-of-use/)
  > in respect of the content contained in the dataset.
* Card summary: "A colossal, cleaned version of Common Crawl's web crawl corpus." ... "It includes heuristics to
  extract only natural language (as opposed to boilerplate and other gibberish) in addition to extensive
  deduplication." (C4's deduplication is exact: repeated 3-sentence spans are removed. It is not a near-duplicate
  filter. Lee et al. 2022, "Deduplicating Training Data Makes Language Models Better" (arXiv 2107.06499), found
  near-duplicates left in C4 with MinHash, and they are found here too; see the LSH results in README.md.)
  Used in T5 (Raffel et al., arXiv 1910.10683).

## Exact selection

Documents are rows in file order: shard 00000 line 0, line 1, ..., then shard 00001, and so on. The first
10,000,000 rows are:

* `c4-train.00000-of-01024.json.gz` … `c4-train.00027-of-01024.json.gz`: all lines (28 shards, 9,976,884 docs; 356,317 or 356,318 per shard)
* `c4-train.00028-of-01024.json.gz`: lines 0 … 23,115 (23,116 docs)

All 29 files were downloaded (8.7 GB). Their SHA-256 sums:

| file | sha256 |
|---|---|
| c4-train.00000-of-01024.json.gz | 8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9 |
| c4-train.00001-of-01024.json.gz | b945059cd1a343cabe311881b7840a6f0363f570e745a0eff0e687e266f6b55d |
| c4-train.00002-of-01024.json.gz | 2967dc7e587ced6ecb9ba617ad2d4c44901467969de5bf5b0f5a9e5b70555d75 |
| c4-train.00003-of-01024.json.gz | b79d9abef5741578929be0d59db9ca652a8276207ef18a944b7a5f11fef5beb6 |
| c4-train.00004-of-01024.json.gz | cd9f98eac2bc6062f55d9a36bd744cc924a78ea2fd998830e0034e4456f5d014 |
| c4-train.00005-of-01024.json.gz | 8ac5907a54dbc7ab9c14624448c7c3f6afed33af9d0a855f1eae955e62e255b9 |
| c4-train.00006-of-01024.json.gz | 8fd9b9a4b74c9414466b245ebda7db041e7bd8603971de51b5db782bd758aac7 |
| c4-train.00007-of-01024.json.gz | 41dd377a1ba6b72eab0260c39c626fe45ab6b649d42d57b311d3ba21a0337cd0 |
| c4-train.00008-of-01024.json.gz | 64da652c235f089a0b52f6db5883ef5f1e9c31edc4c950332b34dd12439c99a5 |
| c4-train.00009-of-01024.json.gz | 807a548efbb10153c9eff0df5733a97a1b51ab1743242530de1b02a8ea17ace7 |
| c4-train.00010-of-01024.json.gz | 3bd0f6f664069c3bd964ce48ceae60ba47b55b54745a4b00c207bdb3a1926b17 |
| c4-train.00011-of-01024.json.gz | 5baa0c010083459ba58e34b4e93bb758caa878f7db6fba0528921329fa1a6cc5 |
| c4-train.00012-of-01024.json.gz | fdee7442c06856e2c4b7665cc51978e9011b5e0a2112c30dd15bc9e53818842d |
| c4-train.00013-of-01024.json.gz | a4ab3b24087781c3577945492525696e182ffd7ca5265b958f49803a02867ecf |
| c4-train.00014-of-01024.json.gz | 62215b2451e71b117018ef73570c944aff890624b384c538950b64c37f184c49 |
| c4-train.00015-of-01024.json.gz | 9893c9f413a1223e7b535527829bcd6df3219929fb1abf8f2a114dd8f6ea0919 |
| c4-train.00016-of-01024.json.gz | bd0ade8b8a57348952ca31c39efdab538f54c852941a225ccd13d0a7170724e3 |
| c4-train.00017-of-01024.json.gz | 4132cfff3f5126d9e783191a5ccc34e5d85938bebf0b8489657805277a227202 |
| c4-train.00018-of-01024.json.gz | 4675ab1d77da3d676d9743dca15bfce8478498f7738f79816a25ed790d28fa46 |
| c4-train.00019-of-01024.json.gz | 1d2f3a6aeb0f6c159295f283d302794cd3eb944cff3fe68691997bb2dc4c7780 |
| c4-train.00020-of-01024.json.gz | b5f26d832a0ec9b0489a27169d94496f5ea33c7fb046868c565c7b5a2407221b |
| c4-train.00021-of-01024.json.gz | 428da5a8d4585de16f6b3f30865a5ca7a8d1ddcd3b6002dcc1283368b0c3d60a |
| c4-train.00022-of-01024.json.gz | 9bc4812ba5e08c0b2d83cd3804129ba3d77cf84ba3d8828159788ee02e155a51 |
| c4-train.00023-of-01024.json.gz | 38843ab4f5c60ed2b9ec0cdc65074eaca454014d5702edd809a266190689d2c3 |
| c4-train.00024-of-01024.json.gz | 4fa0c7ec94445ea57dcecda7864b1346275e711c9820c2c39dbb9fdb95c97674 |
| c4-train.00025-of-01024.json.gz | 0758514fa2e2c133c995c00d5f4abfc14b66582a4eedd0e721bdd95c4632a755 |
| c4-train.00026-of-01024.json.gz | 56a73b9a556d6794d9c706e1b1c7e729fa13b711ddc25dd403b110eb5ed857f1 |
| c4-train.00027-of-01024.json.gz | fea1eabb734cda33d72f3d959234a240080b4fd42cc70494814a8429b087f9e1 |
| c4-train.00028-of-01024.json.gz | 47d1c385952d6c18c431a7294339a030c213b8832f970ac987965b621c8181a1 |

Row r of every output file is the same document, and `doc_index_10M.tsv` maps the row back to (shard, line).

## Signature construction (minhash.cpp)

1. **Text.** JSON-decode `text`, with full `\uXXXX` and surrogate-pair handling. Lone surrogates and invalid UTF-8 become U+FFFD.
2. **Tokens.** A word is a maximal run of word characters: ASCII `[A-Za-z0-9]`, plus every non-ASCII code point
   that is not in a separator table. The separator table covers Latin-1 punctuation and symbols U+0080–00BF, × and ÷, General
   Punctuation U+2000–206F (so ’ “ ” — split words), U+2E00–2E7F, CJK punctuation U+3000–303F, U+FE10–FE1F,
   U+FE30–FE4F, BOM, U+FFFD, and the fullwidth ASCII punctuation blocks. Lower-casing applies to ASCII, Latin-1, Greek
   and Cyrillic capitals. `textlib.py` implements the same tokeniser. Parity check: 100,000 docs of shard
   00001, Python word count == C++ `n_words` for all 100,000 (0 mismatches).
3. **Shingles.** Consecutive 5-word shingles. A doc with fewer than 5 words is one shingle made of all its words.
   **466 docs** have < 5 words, and **0 docs** have 0 words.
4. **Hash.** Each word gets a 64-bit hash: a wyhash-style 128-bit multiply-fold ("mum") over 8-byte blocks, length-seeded.
   The 5 word hashes are folded in order with mum, and the result goes through the splitmix64/murmur3 `fmix64` finaliser.
5. **One Permutation Hashing.** K = 1024 bins. bin = top 10 bits of the hash, value = low 54 bits, and each bin keeps its minimum value.
   On average 781.8 of 1024 bins are empty before densification, because the median doc has 196 words, i.e. about 192 shingles.
6. **Densification.** We use the *optimal densification* of Shrivastava, "Optimal Densification for Fast and Accurate
   Minwise Hashing", ICML 2017. For an empty bin i, probe j = h(i, t) mod 1024 for t = 1, 2, …, where h is a fixed
   fmix64-based hash that does not depend on the document. Stop at the first j that was non-empty *before*
   densification and copy its value. This is not the rotation scheme of Shrivastava & Li (ICML 2014). The optimal
   scheme keeps P[bin_i(A) = bin_i(B)] = J(A,B) for every bin and has lower variance than rotation.
7. **Outputs.**
   * `sig1bit_10M.bin`: bit k = value_k & 1, b-bit minwise hashing with b = 1 (Li & König 2010).
     P[bit equal] ≈ (1+J)/2, so E[Hamming] ≈ 1024·(1−J)/2.
   * `minhash_10M.u32`: value_k mod 2^32.
   * `doc_index_10M.tsv`.
   * `sig1bit_1M.bin`: the first 1,000,000 rows of sig1bit.

Run time: 32.5 s to sign 10.33 M docs (29 shards, 29 threads), then 42 s to write 42 GB.

## Output files (in `$DATA/textdedup/`, i.e. `$TEXTDEDUP_DATA`)

| file | bytes |
|---|---|
| sig1bit_10M.bin | 1,280,000,000 (10M × 128) |
| sig1bit_1M.bin | 128,000,000 |
| minhash_10M.u32 | 40,960,000,000 (10M × 1024 × 4) |
| doc_index_10M.tsv | 1,214,363,640 |
| minhash_stats_10M.txt | statistics below |

## Corpus statistics (N = 10,000,000)

* Words per document: mean **370.6**, median 196, 1st percentile 20, 99th percentile 2,737, max 32,633.
* Exact duplicates:
  * Raw texts: **0** duplicate texts (64-bit text hash). C4 contains no exact duplicate documents.
  * 32-bit MinHash rows: **313 redundant rows**, in 293 groups of 2 to 8. These docs have identical shingle *sets*,
    i.e. J = 1, even though their texts differ (e.g. by punctuation or case only).
  * 1-bit signatures: **3,278 redundant rows**, in 300 groups. The two big groups are not near-duplicates:
    **1,504 rows have the all-zero signature and 1,457 the all-one signature**. These are short or repetitive docs
    with only a few *distinct* shingles. Every bin then holds a copy of one of a few values, so the 1-bit signature
    has only a few bits of entropy. Example: row 938530 has 20 words and 12 distinct shingles, and all 12 of its
    values happen to be even. 8,153 docs have < 10 words and 26,679 have < 14 words (fewer than 10 shingles).
    **Implication for the GPU join:** at Hamming ≤ T, these groups alone produce about 1504²/2 + 1457²/2 ≈ 2.2 M
    pairs at Hamming 0, and more pairs come from near-constant signatures. Filter on n_words, or on the number of
    distinct shingles, before using the pair counts.

## Estimator sanity check

Script: `estimator_check.py`, seed control `estimator_seed_control.py`. Their outputs (`lsh/estimator_check_1M.tsv`,
`lsh/estimator_check_seeds.txt` in the data directory) are not included in `results/`; the tables below are copied from them.

**Method.**
1. Generate candidates with LSH (b = 32, r = 4, bins 0–127) on the 1M prefix: 808,003 distinct colliding pairs.
2. Sample 40,000 candidates uniformly at random and compute the **exact** 5-shingle Jaccard from the texts.
3. Stratify by exact J into 0.05-wide bins over [0.30, 1.00], keeping up to 150 pairs per bin. This gives
   **1,958 pairs**. The [0.95, 1.00] bin has only 8 pairs because exact J in that range is rare among the candidates.
   Stratifying on the exact value, not on an estimate, avoids selecting on the estimator under test.
4. Compare the exact J with two estimates:
   * J1 = 1 − 2·Hamming/1024, from sig1bit.
   * Jm = fraction of equal bins, from the 32-bit file.

Packing check: bit k of sig1bit == minhash_u32[k] & 1 for every sampled row (LSB-first) — **OK**.

Results on the published signatures:

| exact J | n | J1 bias | J1 RMSE | Jm bias | Jm RMSE |
|---|---|---|---|---|---|
| [0.30,0.35) | 150 | −0.0032 | 0.0340 | −0.0042 | 0.0157 |
| [0.35,0.40) | 150 | +0.0125 | 0.0416 | +0.0042 | 0.0167 |
| [0.40,0.45) | 150 | +0.0124 | 0.0397 | +0.0071 | 0.0166 |
| [0.45,0.50) | 150 | +0.0075 | 0.0344 | +0.0053 | 0.0185 |
| [0.50,0.55) | 150 | +0.0136 | 0.0366 | +0.0111 | 0.0212 |
| [0.55,0.60) | 150 | +0.0142 | 0.0353 | +0.0148 | 0.0230 |
| [0.60,0.65) | 150 | +0.0240 | 0.0357 | +0.0182 | 0.0255 |
| [0.65,0.70) | 150 | +0.0207 | 0.0345 | +0.0159 | 0.0233 |
| [0.70,0.75) | 150 | +0.0048 | 0.0301 | +0.0047 | 0.0182 |
| [0.75,0.80) | 150 | +0.0082 | 0.0244 | +0.0063 | 0.0171 |
| [0.80,0.85) | 150 | +0.0057 | 0.0204 | +0.0045 | 0.0153 |
| [0.85,0.90) | 150 | +0.0021 | 0.0170 | +0.0025 | 0.0124 |
| [0.90,0.95) | 150 | −0.0011 | 0.0145 | −0.0010 | 0.0105 |
| [0.95,1.00] | 8 | +0.0112 | 0.0173 | +0.0022 | 0.0081 |
| **all** | 1958 | **+0.0093** | **0.0317** | **+0.0068** | **0.0184** |

For reference, the theoretical RMSE for K = 1024 *independent* hashes over the same pairs is 0.0237 for 1-bit
(√((1−J²)/1024)) and 0.0140 for 32-bit (√(J(1−J)/1024)). OPH with heavy densification (~76% of bins copied) is
expected to be somewhat noisier.

**The small positive bias at J ≈ 0.5–0.7 is a selection effect, not a densification bug.** Evidence:

* The same 1,958 pairs and exact J values were scored again using signatures recomputed with 5 *independent* hash
  functions and probe sequences (`MINHASH_SEED=1..5`, 1M prefix). The overall bias was Jm −0.0013, −0.0033,
  +0.0005, +0.0037, −0.0004 and J1 −0.0006, −0.0022, −0.0000, +0.0031, −0.0020. The mean is ≈ 0, the scatter is
  ±0.003, and the RMSE was Jm 0.016–0.017 and J1 0.029–0.031.
* Only the seed that also *selected* the pairs (seed 0, b = 32 × r = 4 collisions on bins 0–127) shows +0.007 / +0.009.
  Densified bins copy from the band bins, and near-duplicate pairs come in correlated clusters, so selecting on band
  agreement leaks into the other bins as well.
* Two Python simulations on the same pairs agree:
  * An ideal hash (blake2b) with the same densification gave bias −0.002 … −0.006, with ±0.007 seed-to-seed spread
    across 8 seeds.
  * Plain OPH without densification, computed on the union's non-empty bins, was unbiased for both the C++ hash and
    the ideal hash.

The 1-bit estimator has roughly 1.8× the RMSE of the 32-bit one, as expected: each bit carries less than one bit of
information about bin equality.
