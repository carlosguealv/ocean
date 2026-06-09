#!/bin/bash
# Launch lambda forward shards (GPUs 6,7) for the full IPIP-only DPO sweep.
EXP=/home/goutham/ocean/experiment
OUT=/home/goutham/ocean/experiment_artifacts/pa_ipip_full
PYBIN=/home/hak/miniconda3/envs/colm/bin/python3.11
GPUS=(6 7)
cd "$EXP" || exit 1
mkdir -p "$OUT"
for i in 0 1; do
  g=${GPUS[$i]}
  tmux kill-session -t paL$i 2>/dev/null
  tmux new-session -d -s paL$i \
    "cd $EXP && CUDA_VISIBLE_DEVICES=$g PYTHONNOUSERSITE=1 $PYBIN run_pa_full.py \
       --shard-index $i --num-shards 2 --reps 10 --reload-every 20 \
       --tag L --out-dir $OUT --scratch /tmp/pa_full_L$i \
       > /tmp/pa_full_L$i.log 2>&1"
done
sleep 1
echo "lambda shards:"; tmux ls 2>/dev/null | grep '^paL'
