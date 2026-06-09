#!/bin/bash
# Orchestrator for the full IPIP-only DPO sweep. Runs in tmux session paOrch on
# lambda. Every cycle it: keeps the mms control socket alive, syncs CSVs both
# ways (so each machine's resume de-dups against the other), polls union
# coverage, and on reaching TARGET (or both machines idle) stops all shards,
# merges, runs the analysis + 12 plots, and writes PIPELINE_DONE.
set -u
EXP=/home/goutham/ocean/experiment
OUT=/home/goutham/ocean/experiment_artifacts/pa_ipip_full
MMS_OUT=/home/goutham/ocean/experiment_artifacts/pa_ipip_full
PYBIN=/home/hak/miniconda3/envs/colm/bin/python3.11
PY="PYTHONNOUSERSITE=1 $PYBIN"
CM=/tmp/cm_mms
MMS=goutham@mms-large-2.cs.dartmouth.edu
ASK=/tmp/ap_mms.sh
TARGET=2000
RSH="ssh -o ControlPath=$CM"
cd "$EXP" || exit 1

socket_up() {
  ssh -o ControlPath=$CM -O check $MMS 2>/dev/null && return 0
  rm -f $CM
  SSH_ASKPASS=$ASK SSH_ASKPASS_REQUIRE=force DISPLAY=:0 setsid -w ssh -fN \
    -o ControlMaster=auto -o ControlPath=$CM -o ControlPersist=72000 \
    -o StrictHostKeyChecking=accept-new -o NumberOfPasswordPrompts=1 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=4 $MMS < /dev/null 2>/dev/null
}

echo "[orch] start $(date)"
while true; do
  socket_up
  # mms -> lambda (results) ; lambda -> mms (runs only, for dedup)
  rsync -e "$RSH" -q "$MMS:$MMS_OUT/runs_shardM*.csv"  "$OUT/" 2>/dev/null
  rsync -e "$RSH" -q "$MMS:$MMS_OUT/items_shardM*.csv" "$OUT/" 2>/dev/null
  rsync -e "$RSH" -q "$OUT/runs_shardL*.csv" "$MMS:$MMS_OUT/" 2>/dev/null

  COV=$(eval $PY coverage_count.py "$OUT" 2>/dev/null)
  COV=${COV:-0}
  LIVE_L=$(tmux ls 2>/dev/null | grep -c '^paL')
  LIVE_M=$($RSH $MMS "tmux ls 2>/dev/null | grep -c '^paM'" 2>/dev/null || echo 0)
  LIVE_M=${LIVE_M:-0}
  echo "[orch] $(date +%T) coverage=$COV/$TARGET  liveL=$LIVE_L liveM=$LIVE_M"

  if [ "$COV" -ge "$TARGET" ]; then echo "[orch] target reached"; break; fi
  if [ "$LIVE_L" -eq 0 ] && [ "$LIVE_M" -eq 0 ]; then echo "[orch] all shards idle"; break; fi
  sleep 150
done

echo "[orch] stopping shards $(date)"
tmux ls 2>/dev/null | grep '^paL' | cut -d: -f1 | xargs -r -n1 tmux kill-session -t
socket_up
$RSH $MMS "tmux ls 2>/dev/null | grep '^paM' | cut -d: -f1 | xargs -r -n1 tmux kill-session -t" 2>/dev/null

# final sync mms -> lambda
rsync -e "$RSH" -q "$MMS:$MMS_OUT/runs_shardM*.csv"  "$OUT/" 2>/dev/null
rsync -e "$RSH" -q "$MMS:$MMS_OUT/items_shardM*.csv" "$OUT/" 2>/dev/null

echo "[orch] analysis $(date)"
eval $PY analyze_pa_full.py --dir "$OUT" > "$OUT/analysis.log" 2>&1
echo "PIPELINE_DONE $(date)" > "$OUT/PIPELINE_DONE"
rm -f "$ASK"
echo "[orch] DONE $(date)"
tail -50 "$OUT/analysis.log"
