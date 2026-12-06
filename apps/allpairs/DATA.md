# Data for `allpairs`: PubChem ECFP4 (Morgan r=2) fingerprints, 1024 bits

## Files (in `$DATA/fp/`)

| file | rows | bytes | md5 |
|---|---|---|---|
| `pubchem_ecfp4_1024_10M.bin`  | 10,000,000  | 1,280,000,000  | 3ea8db80027f50cc32476ca62bc5f87e |
| `pubchem_ecfp4_1024_10M.cid`  | 10,000,000  | 40,000,000     | 688135974ecca27e79707f826a937149 |
| `pubchem_ecfp4_1024_100M.bin` | 100,000,000 | 12,800,000,000 | 67cc618da9b6da5fbe0992e178b9f6d0 |
| `pubchem_ecfp4_1024_100M.cid` | 100,000,000 | 400,000,000    | 08cadc62376ef1eab2e57d7b3342690f |

The md5 values are those of the files used for the measurements. They depend on the PubChem release (see Source below):
a later `CID-SMILES.gz` gives different files. `make_fingerprints.py` also writes `*.skipped.tsv` (every skipped input
line, with its 0-based line index, CID and reason) and `pubchem_ecfp4_1024_summary.json`.

- **`.bin`**: raw binary with no header. Each molecule takes 128 bytes. Bit k of the fingerprint is at byte `k//8`, bit position `k%8` (LSB-first). This is exactly `numpy.packbits(bits, bitorder='little')`. Load with `np.fromfile(p, np.uint8).reshape(-1, 128)` or view it as `uint64[N,16]`. Note that word w then holds bits 64w..64w+63, bit j of the word = fp bit 64w+j, because the machine is little-endian. This is the input format of `allpairs` (`k=1024`, 128 bytes per row).
- **`.cid`**: uint32 little-endian PubChem CIDs, aligned row by row with the `.bin` file. CIDs strictly increase. The 10M set covers CID 1..11,595,793. The 100M set covers CID 1..147,801,630.
- **Rows**: in input-file order. The 10M files are byte-identical to the first 10M rows of the 100M files (checked by `--verify`).

## Source

- URL: https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz
- Download date: 2026-12-06. Server Last-Modified: Sat, 05 Dec 2026 10:28:25 GMT. Size: 1,491,088,161 bytes.
- md5: 4a0f6b0be8e7de707de8e273fabf7b6b. This matches the published `CID-SMILES.gz.md5`.
- The file has 125,069,672 lines of the form `CID<TAB>SMILES`. Only the first 100,013,788 lines were used.
- The raw `.gz` is only needed while building the fingerprints and can be deleted afterwards.

### License / usage policy

NCBI Website and Data Usage Policies and Disclaimers (https://www.ncbi.nlm.nih.gov/home/about/policies/), fetched 2026-12-06. Verbatim:

> **Molecular Data Usage.** Databases of molecular data on the NCBI Web site include such examples as nucleotide sequences (GenBank), protein sequences, macromolecular structures, molecular variation, gene expression, and mapping data. They are designed to provide and encourage access within the scientific community to sources of current and comprehensive information. Therefore, NCBI itself places no restrictions on the use or distribution of the data contained therein. Nor do we accept data when the submitter has requested restrictions on reuse or redistribution. However, some submitters of the original data (or the country of origin of such data) may claim patent, copyright, or other intellectual property rights in all or a portion of the data (that has been submitted). NCBI is not in a position to assess the validity of such claims and since there is no transfer of rights from submitters to NCBI, NCBI has no rights to transfer to a third party. Therefore, NCBI cannot provide comment or unrestricted permission concerning the use, copying, or distribution of the information contained in the molecular databases.

The same page, on copyright:

> Information that is created by or for the US government on this site is within the public domain. [...] NOTE: This site contains resources which incorporate material contributed or licensed by individuals, companies, or organizations that may be protected by U.S. and foreign copyright laws. These include, but are not limited to PubMed Central (PMC) [...], Bookshelf [...], OMIM [...], and PubChem. All persons reproducing, redistributing, or making commercial use of this information are expected to adhere to the terms and conditions asserted by the copyright holder.

In short, NCBI places no restrictions on PubChem compound records. The page does not say "public domain" about PubChem data itself, and it lists PubChem among the resources that may contain third-party material. These are bare structure identifiers (CID + SMILES) turned into hashed fingerprints, which is a standard, widely redistributed use. A separate PubChem-specific policy page (`pubchem.ncbi.nlm.nih.gov/docs/policies`) returned 404 when checked on 2026-12-06. Check the current NCBI/PubChem policies yourself before redistributing anything derived from the data. No PubChem data or fingerprints are included in this repository.

## Fingerprint parameters

- RDKit 2026.09.2 (pip wheel `rdkit==2026.9.2`), numpy 2.2.6, Python 3.10.17.
- Molecule: `Chem.MolFromSmiles(smiles)` with default sanitization. Lines where it returns None or raises are skipped.
- Fingerprint: `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)`, with every other option left at its default:
  - standard Morgan (ECFP-like) atom invariants
  - `includeChirality=False`
  - bond types used
  - no count simulation
  - `includeRedundantEnvironments=False`
  - bits taken from `gen.GetFingerprintAsNumPy(mol)`
- Verification: on 2,010 rows of the 100M file the stored bits were compared three ways. The rows were rows 0-4, the last 5, and 2,000 random rows with seed 0. Their SMILES were re-read from the source file by CID.
  - The generator's on-bits are identical to `AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)`, the legacy API.
  - Decoding the file with `(byte[k//8] >> (k%8)) & 1` gives the same bits.
  - So does `np.unpackbits(row, bitorder='little')`.
  - Result: 2010/2010 match, 0 mismatches. Example: CID 1 has on-bits [1, 11, 33, 69, 80, 125, 172, ...] and 26 bits set.

## Counts

| | 10M file | 100M file |
|---|---|---|
| input lines consumed | 10,000,215 | 100,013,788 |
| skipped total | 215 | 13,788 |
| skipped: RDKit parse/sanitize failure | 215 | 13,775 |
| skipped: >60 s in MolFromSmiles ("timeout") | 0 | 13 |
| malformed lines / bad CID | 0 | 0 |

The **timeout** rows are 13 lines (CIDs 101153283, 122208752, 132512058, 132512059, 132542321, 134832252, 134954252, 134954253, 134954318, 135022421, 135022487, 138962464, 138962548). They are very large fused polycyclic aromatics and nanographene-like SMILES of 350-700 characters. On these, `MolFromSmiles` did not return. Some of them ran for more than 7 minutes without returning, and a standalone test did not finish in 120 s. The script therefore computes each chunk in a forked child that reports its current line. If one molecule exceeds 60 s, the child is killed, the line is recorded as `timeout`, and the chunk is recomputed without it. This is the only timing-dependent part of the pipeline. The 10M prefix has no timeouts and is fully deterministic.

### Popcount (bits set per molecule)

| | mean | std | median | min | max | rows with 0 bits |
|---|---|---|---|---|---|---|
| 100M | 44.904 | 13.456 | 43 | 1 | 339 | 0 |
| 10M | 46.677 | 12.522 | 47 | 1 | 186 | 0 |

## Commands

Run from the repository root. `$DATA` is any directory with about 15 GB free (plus ~1.5 GB for the download).

```bash
python3 -m venv venv_chem && venv_chem/bin/pip install --no-cache-dir rdkit numpy
PY=venv_chem/bin/python
mkdir -p $DATA/pubchem_raw && cd $DATA/pubchem_raw
curl -s -O https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz
curl -s -O https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz.md5
md5sum -c CID-SMILES.gz.md5
cd -

# build (100 worker processes, 100k-line chunks; the 10M file is written first, then the 100M file)
$PY -I apps/allpairs/make_fingerprints.py \
  --input $DATA/pubchem_raw/CID-SMILES.gz --outdir $DATA/fp --chunk-dir $DATA/fp_chunks \
  --n 100000000 --small-n 10000000 --procs 100 --chunk-lines 100000 --max-inflight 400 --timeout 60 \
  --log $DATA/fp/make_fingerprints.log

# verify bit layout, popcounts, and that 10M == prefix of 100M
$PY -I apps/allpairs/make_fingerprints.py --verify \
  --input $DATA/pubchem_raw/CID-SMILES.gz \
  --verify-files $DATA/fp/pubchem_ecfp4_1024_100M.{bin,cid} $DATA/fp/pubchem_ecfp4_1024_10M.{bin,cid}

rm -rf $DATA/fp_chunks $DATA/pubchem_raw/CID-SMILES.gz
```

## Build time

On the 2x Xeon Platinum 8481C machine (208 threads, shared with another job at the time): download about 2 min,
fingerprint build 433 s in total (the 10M file was ready after 39 s; most of the tail was spent on the timeout
molecules), verification 70 s. The output is deterministic except for which molecules hit the 60 s timeout (see above);
the 10M prefix has no timeouts, and a rerun produced byte-identical 10M files.
