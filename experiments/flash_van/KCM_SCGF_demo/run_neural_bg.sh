#!/bin/bash
# Launch a neural-proposal run detached from the shell so it survives SSH loss.
#   ./run_neural_bg.sh <gpu> <tag> [extra args...]
set -u
GPU=$1; TAG=$2; shift 2
LOG="logs/neural_${TAG}.log"
mkdir -p logs
CUDA_VISIBLE_DEVICES=$GPU nohup setsid python -u train_neural.py \
    --device cuda:0 "$@" > "$LOG" 2>&1 &
echo "PID $! -> $LOG (GPU $GPU)"
