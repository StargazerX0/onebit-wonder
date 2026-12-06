#!/bin/bash
# Engine measurements on the full MS MARCO collection. usage: run_full.sh <gpus e.g. 4 or 0,1,2,3,4,5> <tag>
# Appends to results/maxsim_full_bitcore.csv; result files for the quality evaluation go to $E/results/.
set -e
GPUS=$1; TAG=$2
B=${BUILD:-build}; E=${BITCORE_DATA:-data}/maxsim/enc/msmarco_full
CSV=results/maxsim_full_bitcore.csv
[ -f $CSV ] || echo "dir,N,tokens,padded_slots,fixed,gpus,Q,batch,k,kprime,kout,total_ms,qps,binary_ms,rerank_ms,lat_mean_ms,lat_p50_ms,lat_p99_ms,bit_mac_per_s,gpu_code_GB,pack_s,overflow,exact" > $CSV
run() { echo "== $*"; $B/maxsim2 $E gpus=$GPUS csv=$CSV "$@" 2>&1 | grep -vE "^maxsim2:|query binarization"; }
# 1. binary stage only, all queries in one batch, exactness vs the torch reference (all 6,980 queries x top-1000)
run k=1000 reps=2 ref=$E/results/ref_binary_top1000.bin
# 2. end to end (binary top-k' -> float rerank), all queries in one batch, k' sweep; outputs for the quality table
for kp in 10 20 50 100 200 500 1000; do run k=$kp kprime=$kp kout=$kp reps=2 outrr=$E/results/bitcore_rr_kp${kp}_$TAG.bin; done
# 3. batch-size sweep (latency), end to end at k'=100; small batches on the first 512 queries
run k=100 kprime=100 kout=100 reps=1 batch=64
for b in 8 2 1; do run k=100 kprime=100 kout=100 reps=1 batch=$b nq=512; done
