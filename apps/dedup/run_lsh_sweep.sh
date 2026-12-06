#!/usr/bin/env bash
# usage: apps/dedup/run_lsh_sweep.sh <hashes.bin> <N> <T> <truth_pairs.bin> [threads=64] [csv=results/dedup_lsh.csv]
#        env: LS="1 2 4 8 16 32 64"  BS="16 20 24 28 32"  SEED=1  CAP=0  FAISS=0 (1 = also run the FAISS
#             IndexBinaryMultiHash baseline for every (L,b) with L*b <= 256, appended to ${csv%.csv}_faiss.csv)
#             BUILD (directory with lsh_baseline, default <repo>/build)  PY (default python3; FAISS=1 needs faiss-cpu)
# Sweeps lsh_baseline over L x b for one threshold T and appends one row per run to the CSV
# (columns N,T,L,b,threads,seconds,candidates,found,truth,recall; header written if the file is new).
# Rows are identified by N. Full per-run output is echoed to stdout.
set -euo pipefail
if [ $# -lt 4 ]; then sed -n '2,8p' "$0"; exit 1; fi
H=$1; N=$2; T=$3; TRUTH=$4; THREADS=${5:-64}
DIR=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$DIR/../.." && pwd)
CSV=${6:-$REPO/results/dedup_lsh.csv}
LS=${LS:-"1 2 4 8 16 32 64"}; BS=${BS:-"16 20 24 28 32"}; SEED=${SEED:-1}; CAP=${CAP:-0}; FAISS=${FAISS:-0}
PY=${PY:-python3}
BIN=${BUILD:-$REPO/build}/lsh_baseline
if [ ! -x "$BIN" ]; then echo "$BIN not found: run 'make' at the repository root (or set BUILD)" >&2; exit 1; fi
[ -f "$CSV" ] || echo "N,T,L,b,threads,seconds,candidates,found,truth,recall" > "$CSV"
for b in $BS; do
  for L in $LS; do
    out=$("$BIN" "$H" "$N" "$T" "$L" "$b" "$THREADS" "$TRUTH" "$SEED" "$CAP")
    echo "$out" | sed -n '2,3p' | sed "s/^/[L=$L b=$b] /"
    echo "$out" | grep '^CSV,' | cut -d, -f2- >> "$CSV"
  done
done
if [ "$FAISS" = 1 ]; then
  FCSV=${CSV%.csv}_faiss.csv
  for b in $BS; do
    for L in $LS; do
      [ $((L * b)) -le 256 ] || continue
      "$PY" "$DIR/faiss_multihash.py" "$H" "$N" "$T" "$L" "$b" "$THREADS" "$TRUTH" --seed "$SEED" --csv "$FCSV" | sed -n '2,3p' | sed "s/^/[faiss L=$L b=$b] /"
    done
  done
fi
