#!/bin/bash
# Detached driver for the 3D Ising + field bootstrap sweep.
#
# Runs the sweep and then the plot, fully detached from any login session:
# started under setsid with stdin closed and output redirected, so it survives
# SSH disconnects and agent/session teardown (the previous attempts died because
# the whole process group was reclaimed).
#
# Usage:  setsid nohup ./run_field_bootstrap.sh > /dev/null 2>&1 < /dev/null &
# Resume: the sweep writes a column at a time and is restarted with --resume,
#         so re-running this script continues instead of starting over.

set -u
cd "$(dirname "$0")"

GPU=${GPU:-5}
OUT=out/amis_L4_field2d.json
LOG=out/field_bootstrap.log
FIG=fig_ising3d_field.pdf

echo "=== started $(date -Is) on GPU ${GPU} ===" >> "$LOG"

CUDA_VISIBLE_DEVICES=$GPU python -u amis_3d_field.py \
    --ckpt out/L4_field/model.pt \
    --out "$OUT" \
    --n_boot 60 \
    --n_mcmc_boot 20000 \
    --resume >> "$LOG" 2>&1
rc=$?
echo "=== sweep exit=$rc $(date -Is) ===" >> "$LOG"

if [ $rc -ne 0 ]; then
    echo "sweep failed; not plotting" >> "$LOG"
    exit $rc
fi

python -u plot_3d_field.py --amis "$OUT" --out "$FIG" >> "$LOG" 2>&1
echo "=== plot exit=$? $(date -Is) ===" >> "$LOG"
echo "=== ALL DONE ===" >> "$LOG"
