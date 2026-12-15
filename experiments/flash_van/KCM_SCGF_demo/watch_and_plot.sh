#!/bin/bash
# Wait for a running training job to finish, then plot automatically.
# Detached via setsid, so it survives SSH disconnection.
#
#   ./watch_and_plot.sh <pid> <result_dir> <tag> [ref_dir] [ref_tag]
set -u
PID=$1; RDIR=$2; TAG=$3; REFD=${4:-}; REFT=${5:-}
LOG="logs/watch_${TAG}.log"
mkdir -p logs figs

{
  echo "[$(date '+%F %T')] watching PID $PID for $RDIR/scgf_neural_$TAG.txt"
  while kill -0 "$PID" 2>/dev/null; do sleep 30; done
  echo "[$(date '+%F %T')] training process exited"

  RES="$RDIR/scgf_neural_$TAG.txt"
  for i in $(seq 1 20); do
    [ -s "$RES" ] && break
    sleep 15
  done
  if [ ! -s "$RES" ]; then
    echo "[$(date '+%F %T')] ERROR: $RES never appeared - training likely failed"
    tail -30 "logs/neural_${TAG%%_*}"*.log 2>/dev/null
    exit 1
  fi

  ARGS=(--dir "$RDIR" --tag "$TAG")
  [ -n "$REFD" ] && ARGS+=(--ref_dir "$REFD" --ref_tag "$REFT")
  echo "[$(date '+%F %T')] plotting: python plot_neural.py ${ARGS[*]}"
  python plot_neural.py "${ARGS[@]}"

  NA=$(grep -vc '^#' "$RDIR/anchors_$TAG.txt")
  L=$(echo "$TAG" | sed -n 's/.*_L\([0-9]*\)_.*/\1/p')
  M=$(echo "$TAG" | cut -d_ -f1)
  DEST="figs/fig_kcm_neural_L${L}_${M}_${NA}anchors"
  cp "$RDIR/fig_neural_$TAG.pdf" "$DEST.pdf"
  cp "$RDIR/fig_neural_$TAG.png" "$DEST.png"
  echo "[$(date '+%F %T')] copied to $DEST.pdf"

  # refresh the combined rebuttal figures too
  python plot_rebuttal.py --which both && echo "[$(date '+%F %T')] refreshed figs/fig_kcm_main, fig_kcm_support"
  echo "[$(date '+%F %T')] DONE"
} > "$LOG" 2>&1 &

WPID=$!
disown $WPID 2>/dev/null || true
echo "watcher PID $WPID -> $LOG"
