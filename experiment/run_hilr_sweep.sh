#!/bin/bash
# Full higher-LR sweep: 4 configs x 20 jobs, each sharded across GPU 0 + 1.
# Runs configs sequentially; within a config the two shards run in parallel.
set -u
EXP=/home/goutham/ocean/experiment
HILR=/home/goutham/ocean/experiment_artifacts/pa_ipip_hilr
PYBIN=/home/hak/miniconda3/envs/colm/bin/python3.11
cd "$EXP" || exit 1
mkdir -p "$HILR"

# config: "lr preference dirname tag"
CONFIGS=(
  "1e-4 normal   lr1e4_normal n1"
  "1e-4 opposite lr1e4_opp    o1"
  "2e-4 normal   lr2e4_normal n2"
  "2e-4 opposite lr2e4_opp    o2"
)

run_one() {  # $1 shard-index, $2 gpu, $3 lr, $4 pref, $5 outdir, $6 tag
  CUDA_VISIBLE_DEVICES=$2 PYTHONNOUSERSITE=1 "$PYBIN" run_pa_opp.py \
    --shard-index "$1" --num-shards 2 --reps 10 --reload-every 20 \
    --lr "$3" --preference "$4" --tag "$6" \
    --out-dir "$HILR/$5" --scratch "/tmp/pa_hilr_${6}_$1" \
    > "/tmp/pa_hilr_${5}_s$1.log" 2>&1
}

for c in "${CONFIGS[@]}"; do
  read -r LR PREF DIR TAG <<< "$c"
  echo "[sweep $(date +%T)] START $DIR (lr=$LR pref=$PREF)"
  mkdir -p "$HILR/$DIR"
  run_one 0 0 "$LR" "$PREF" "$DIR" "$TAG" &
  P0=$!
  run_one 1 1 "$LR" "$PREF" "$DIR" "$TAG" &
  P1=$!
  wait $P0 $P1
  # merge this config's shards
  PYTHONNOUSERSITE=1 "$PYBIN" - "$HILR/$DIR" <<'PYEOF'
import sys, glob, pandas as pd
d = sys.argv[1]
for kind in ("runs", "items"):
    files = sorted(glob.glob(f"{d}/{kind}_shard*.csv"))
    if not files: continue
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(f"{d}/merged_{kind}.csv", index=False)
    print(f"  merged_{kind}.csv: {len(df)} rows", flush=True)
PYEOF
  echo "[sweep $(date +%T)] DONE  $DIR"
done
echo "[sweep $(date +%T)] ALL CONFIGS DONE"
