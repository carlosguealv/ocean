#!/usr/bin/env bash
# Self-contained orchestrator for the IPIP-PA race. Runs inside a tmux session
# on lambda so it survives the Claude session closing. Polls union coverage of
# (person,n,b) across lambda + mms + dsail2; when all 2000 jobs are covered (or
# lambda alone finishes), it stops every shard, pulls all results, dedups, and
# builds the plots/report. Fully autonomous.
set -u
LAM=/home/goutham/ocean/experiment_artifacts/pa_ipip
EXP=/home/goutham/ocean/experiment
PY=/home/hak/miniconda3/envs/colm/bin/python3.11
LOGD=$EXP/logs
TOTAL=2000

DS_SSH="ssh -o ControlPath=/tmp/cm_dsail2 -o BatchMode=yes -o ConnectTimeout=20"
MM_SSH="ssh -o ControlPath=/tmp/cm_mms -o BatchMode=yes -o ConnectTimeout=20"
DS_H=coolguy@dsail2.cs.dartmouth.edu
MM_H=goutham@mms-large-2.cs.dartmouth.edu
DS_DIR=/home/coolguy/ocean/experiment_artifacts/pa_ipip
MM_DIR=/home/goutham/ocean/experiment_artifacts/pa_ipip

pull() {  # pull runs+items csvs from remotes into the lambda dir (tags keep names distinct)
  rsync -az -e "$DS_SSH" "$DS_H:$DS_DIR/runs_shard*.csv"  "$LAM"/ >/dev/null 2>&1
  rsync -az -e "$DS_SSH" "$DS_H:$DS_DIR/items_shard*.csv" "$LAM"/ >/dev/null 2>&1
  rsync -az -e "$MM_SSH" "$MM_H:$MM_DIR/runs_shard*.csv"  "$LAM"/ >/dev/null 2>&1
  rsync -az -e "$MM_SSH" "$MM_H:$MM_DIR/items_shard*.csv" "$LAM"/ >/dev/null 2>&1
}

union_count() { awk -F, 'FNR>1{print $1","$2","$3}' "$LAM"/runs_shard*.csv 2>/dev/null | sort -u | wc -l; }

finalize() {
  echo "[orch $(date +%H:%M)] FINALIZING"
  # stop remote shards (data already on disk; in-flight jobs are simply dropped)
  $DS_SSH "$DS_H" 'for s in 0ds 1ds; do tmux kill-session -t pa_ipip_s$s 2>/dev/null; done' 2>/dev/null
  $MM_SSH "$MM_H" 'for s in 0mm 1mm; do tmux kill-session -t pa_ipip_s$s 2>/dev/null; done' 2>/dev/null
  tmux kill-session -t pa_ipip_s0 2>/dev/null; tmux kill-session -t pa_ipip_s1 2>/dev/null
  sleep 3
  pull   # final pull after everything has flushed
  echo "[orch] running analyzer"
  cd "$EXP" && PYTHONNOUSERSITE=1 PYTHONPATH="$EXP" "$PY" pa_analyze_ipip.py --pa-dir "$LAM" \
      > "$LOGD/pa_ipip_analyze.log" 2>&1
  echo "[orch] analyzer rc=$? -> $LAM" | tee -a "$LOGD/pa_ipip_analyze.log"
  date > "$LAM/PIPELINE_DONE"
  ls -la "$LAM"/*.png "$LAM"/PA_REPORT.md "$LAM"/pa_summary.csv 2>/dev/null
}

for i in $(seq 1 400); do
  pull
  uni=$(union_count)
  ldone=0
  grep -qa 'DONE ->' "$LOGD/pa_ipip_s0.log" 2>/dev/null && grep -qa 'DONE ->' "$LOGD/pa_ipip_s1.log" 2>/dev/null && ldone=1
  echo "[orch $i $(date +%H:%M)] union=$uni/$TOTAL lambda_done=$ldone"
  if [ "${uni:-0}" -ge "$TOTAL" ] || [ "$ldone" = 1 ]; then
    finalize; break
  fi
  sleep 300
done
echo "[orch] EXIT"
sleep 86400
