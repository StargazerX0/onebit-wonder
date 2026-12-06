#!/usr/bin/env bash
# Image near-duplicate detection end to end, on a FROZEN image file (it must not change while this runs).
# usage: apps/dedup/run_dedup.sh <images.npy> <N> <T> [gpu=0] [tag=full]
#   1. pHash-256 of every image (CPU)                          -> $DATA/dedup/phash_<tag>.bin
#   2. exact all-pairs Hamming <= 64 on the 1-bit tensor core  -> $DATA/dedup/pairs_<tag>.bin  (i, j, hamming),
#      then the same join at Hamming <= T (the timed dedup run)
#   3. distance histogram, band contact sheets, duplicate groups at T, 50 random group sheets (seed 5)
#   4. keep mask for cleaning the image set                    -> $DATA/dedup/<tag>_T<T>_keep.npy
# Environment: BUILD (binaries, default <repo>/build), DATA (data directory, default ./data), PY (default python3,
# needs numpy + Pillow), RESULTS (default <repo>/results), SAMPLES (contact sheets, default apps/dedup/samples;
# note that the default overwrites the shipped audit sheets for the same T).
# The LSH baseline sweep is separate: apps/dedup/run_lsh_sweep.sh $DATA/dedup/phash_<tag>.bin N T $DATA/dedup/pairs_<tag>.bin
set -euo pipefail
if [ $# -lt 3 ]; then sed -n '2,12p' "$0"; exit 1; fi
IMG=$1; N=$2; T=$3; GPU=${4:-0}; TAG=${5:-full}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
B=${BUILD:-$REPO/build}
DATA=${DATA:-data}
D=$DATA/dedup
PY=${PY:-python3}
R=${RESULTS:-$REPO/results}
S=${SAMPLES:-$HERE/samples}
mkdir -p "$D" "$R" "$S"
echo "== pHash"; time "$B/phash" "$IMG" "$D/phash_$TAG.bin" "$N"
echo "== all-pairs Hamming<=64 (analysis list)"
"$B/allpairs" "$D/phash_$TAG.bin" "$N" k=256 ham=64 gpus="$GPU" sample=1000000 out="$D/pairs_$TAG.bin" csv="$R/dedup_allpairs.csv" | tee "$R/dedup_allpairs_${TAG}_ham64.txt"
echo "== all-pairs Hamming<=$T (the dedup run; timing)"
"$B/allpairs" "$D/phash_$TAG.bin" "$N" k=256 ham="$T" gpus="$GPU" sample=1000000 csv="$R/dedup_allpairs.csv" | tee "$R/dedup_allpairs_${TAG}_ham$T.txt"
echo "== distance histogram"
"$PY" - "$D/pairs_$TAG.bin" <<'PYEOF' | tee "$R/dedup_hist_$TAG.txt"
import sys
import numpy as np
p = np.fromfile(sys.argv[1], dtype=np.int32).reshape(-1, 3)
h = np.bincount(p[:, 2], minlength=65)
print("pairs with Hamming <= 64:", len(p)); print("d : count")
for d in range(0, 65, 2): print(d, h[d])
PYEOF
echo "== band sheets"
"$PY" "$HERE/band_sheets.py" "$D/pairs_$TAG.bin" "$IMG" "$N" --outdir "$S/bands_$TAG" --hashes "$D/phash_$TAG.bin"
echo "== groups at T=$T"
"$PY" "$HERE/cluster.py" "$D/pairs_$TAG.bin" "$N" "$T" "$D/${TAG}_T$T" | tee "$R/dedup_groups_${TAG}_T$T.txt"
cp "$D/${TAG}_T${T}_stats.json" "$R/dedup_groups_${TAG}_T$T.json"
echo "== 50 random groups (seed 5)"
"$PY" "$HERE/group_sheets.py" "$D/${TAG}_T${T}_groups.npy" "$D/pairs_$TAG.bin" "$IMG" "$N" "$T" 5 50 "$S" --hashes "$D/phash_$TAG.bin"
