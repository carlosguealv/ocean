#!/usr/bin/env bash
set -euo pipefail

cd /home/goutham/ocean/experiment
mkdir -p logs

PYTHON=/home/hak/miniconda3/envs/colm/bin/python3.11
export PYTHONNOUSERSITE=1

launch_one() {
  local shard="$1"
  local gpu="$2"
  log="logs/pa_resume_gpu${gpu}_shard${shard}.log"
  scratch="/tmp/pa_dpo_scratch_gpu${gpu}"
  echo "launch shard=${shard} gpu=${gpu} log=${log}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" -u run_pa_experiment.py \
    --shard-index "${shard}" \
    --num-shards 4 \
    --resume \
    --out-dir ../experiment_artifacts/pa \
    --scratch "${scratch}" \
    > "${log}" 2>&1 &
}

# Run all shards on GPUs 4, 6, and 7. GPU 5 is occupied by another user's job,
# so the fourth shard runs in a second wave after GPU 4 frees.
launch_one 0 4
launch_one 1 6
launch_one 2 7
wait

launch_one 3 4

wait
