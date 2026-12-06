#!/usr/bin/env bash
# Download the first NSHARDS C4 English train shards (allenai/c4, ODC-By) into OUT_DIR.
# usage: download_c4.sh [OUT_DIR] [NSHARDS]
#   OUT_DIR defaults to $TEXTDEDUP_DATA/raw, i.e. ${DATA:-data}/textdedup/raw; NSHARDS defaults to 29 (~8.7 GB).
set -e
OUT=${1:-${TEXTDEDUP_DATA:-${DATA:-data}/textdedup}/raw}; NSHARDS=${2:-29}
mkdir -p "$OUT"; cd "$OUT"
seq 0 $((NSHARDS-1)) | xargs -P 4 -I{} sh -c 'f=$(printf "c4-train.%05d-of-01024.json.gz" {}); [ -s "$f" ] && gzip -t "$f" 2>/dev/null && exit 0; nice -n 10 curl -sSL --retry 5 -o "$f.part" "https://huggingface.co/datasets/allenai/c4/resolve/main/en/$f" && mv "$f.part" "$f"'
curl -sSL -o README_c4_card.md https://huggingface.co/datasets/allenai/c4/raw/main/README.md
sha256sum c4-train.*.json.gz > SHA256SUMS
