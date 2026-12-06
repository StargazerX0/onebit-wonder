#!/usr/bin/env bash
# CPU MinHash-LSH baseline sweep (1M prefix and 10M), verify mode, threshold 0.8.
# Appends to results/textdedup_lsh.csv (override with CSV=...); logs + pair files go to $TEXTDEDUP_DATA/lsh.
# Env: TEXTDEDUP_DATA (default ${DATA:-data}/textdedup), BUILD (directory with the minhash_lsh binary, default
#      <repo>/build), THREADS (default 16, as in the published CSV), CAP (default 20000), NS, BRS.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
D=${TEXTDEDUP_DATA:-${DATA:-data}/textdedup}
BUILD=${BUILD:-$ROOT/build}
CSV=${CSV:-$ROOT/results/textdedup_lsh.csv}
T=${THREADS:-16}
CAP=${CAP:-20000}
export OMP_WAIT_POLICY=passive   # do not spin: the machine is shared with timing-sensitive jobs
mkdir -p "$D/lsh"
for N in ${NS:-1000000 10000000}; do
  tag=$([ $N = 1000000 ] && echo 1M || echo 10M)
  for br in ${BRS:-14x8 20x5 9x13 32x4}; do
    b=${br%x*}; r=${br#*x}
    # (reading the band columns from the 41 GB file is timed separately as seconds_load)
    nice -n 10 "$BUILD/minhash_lsh" "$D/minhash_10M.u32" $N $b $r $T verify thr=0.8 cap=$CAP \
      out="$D/lsh/pairs_${tag}_b${b}r${r}_t0.8.bin" csv="$CSV" capped_log="$D/lsh/capped_${tag}_b${b}r${r}.tsv" \
      2>&1 | tee "$D/lsh/log_${tag}_b${b}r${r}.txt"
  done
done
