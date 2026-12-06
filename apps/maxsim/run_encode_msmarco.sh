#!/usr/bin/env bash
# Encode the MS MARCO subset with ColBERTv2: one shard per GPU in parallel, then merge + encode the queries.
# Environment (all optional):
#   BITCORE_DATA  data root (default ./data); DATA/OUT default to $BITCORE_DATA/maxsim/{data,enc}/msmarco_2m
#   GPUS          space-separated GPU ids, one shard each (default "0 1 2 3")
#   PY            Python interpreter with torch + transformers (default python3)
#   EXTRA         extra arguments for encode_corpus.py (e.g. "--doc_maxlen 300")
# Logs: $OUT/logs/enc_<k>.log
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${BITCORE_DATA:-data}/maxsim
PY=${PY:-python3}
DATA=${DATA:-$ROOT/data/msmarco_2m}
OUT=${OUT:-$ROOT/enc/msmarco_2m}
EXTRA=${EXTRA:-}
read -r -a G <<< "${GPUS:-0 1 2 3}"
N=${#G[@]}
mkdir -p "$OUT/logs"
t0=$(date +%s)
for k in $(seq 0 $((N - 1))); do
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=${G[$k]} "$PY" "$HERE/encode_corpus.py" --data "$DATA" --out "$OUT" \
    --shard "$k" --nshards "$N" --bsize 1024 $EXTRA > "$OUT/logs/enc_$k.log" 2>&1 &
done
wait
t1=$(date +%s); echo "encode wall: $((t1 - t0)) s"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=${G[0]} "$PY" "$HERE/encode_corpus.py" --data "$DATA" --out "$OUT" --merge --nshards "$N" --queries $EXTRA
echo "total wall incl. merge+queries: $(( $(date +%s) - t0 )) s"
