#!/bin/bash
# Launch mms reverse shards (GPUs 0,1,3,4,5) for the full IPIP-only DPO sweep.
# Run this ON mms.
EXP=/home/goutham/ocean/experiment
OUT=/home/goutham/ocean/experiment_artifacts/pa_ipip_full
PY=/home/goutham/ocean/.venv_ipip/bin/python
GPUS=(0 1 3 4 5)        # shard-index i -> physical GPU GPUS[i]  (GPU 2 is taken)
cd "$EXP" || exit 1
mkdir -p "$OUT"
for i in 0 1 2 3 4; do
  g=${GPUS[$i]}
  tmux kill-session -t paM$i 2>/dev/null
  tmux new-session -d -s paM$i \
    "cd $EXP && CUDA_VISIBLE_DEVICES=$g $PY run_pa_full.py \
       --shard-index $i --num-shards 5 --reps 10 --reverse --reload-every 20 \
       --tag M --out-dir $OUT --scratch /tmp/pa_full_M$i \
       > /tmp/pa_full_M$i.log 2>&1"
done
sleep 1
echo "mms shards:"; tmux ls 2>/dev/null | grep '^paM'
