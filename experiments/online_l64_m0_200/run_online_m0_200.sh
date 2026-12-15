#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: $0 GPU_A GPU_B CHECKPOINT PYTHON [OUTPUT_DIR]" >&2
  exit 2
fi
GPU_A="$1"
GPU_B="$2"
CHECKPOINT="$(realpath "$3")"
PYTHON="$4"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_DIR="$ROOT/data/online_l64_m0_200"
OUTPUT_DIR="${5:-$ROOT/reproduction-runs/fig3_m0_200}"
ONLINE_DIR="$OUTPUT_DIR/online"
FIGURE_DIR="$OUTPUT_DIR/figures"
SCRIPT="$ROOT/experiments/online_l64_m0_200/online_100_m0_200.py"
RENDER="$ROOT/experiments/online_l64_m0_200/render_m0_200.py"

[[ "$GPU_A" =~ ^[0-9]+$ && "$GPU_B" =~ ^[0-9]+$ && "$GPU_A" != "$GPU_B" ]]
[[ -f "$CHECKPOINT" && -x "$PYTHON" ]]
mkdir -p "$ONLINE_DIR/logs" "$FIGURE_DIR"
exec 9>"$ONLINE_DIR/launcher.lock"
flock -n 9 || { echo "An m0=200 launcher already holds this output directory" >&2; exit 3; }

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export L64_CHECKPOINT="$CHECKPOINT"

check_gpu_idle() {
  local gpu="$1" row apps
  row="$(nvidia-smi -i "$gpu" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' )"
  IFS=, read -r idx memory util <<< "$row"
  [[ "$idx" == "$gpu" && "$memory" -lt 100 && "$util" == 0 ]] || {
    echo "GPU $gpu is not idle: $row" >&2
    return 1
  }
  apps="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)"
  [[ -z "$apps" ]] || { echo "GPU $gpu has compute processes: $apps" >&2; return 1; }
}

check_gpu_idle "$GPU_A"
check_gpu_idle "$GPU_B"
for gpu in "$GPU_A" "$GPU_B"; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.version.cuda, torch.cuda.get_device_capability(0))'
done

if [[ -e "$ONLINE_DIR/baselines.csv" ]]; then
  cmp "$DATA_DIR/baselines.csv" "$ONLINE_DIR/baselines.csv"
else
  cp "$DATA_DIR/baselines.csv" "$ONLINE_DIR/baselines.csv"
fi

run_gpu_shard() {
  local gpu="$1" mode="$2" shard="$3" log="$4"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u "$SCRIPT" "$mode" \
    --data-dir "$DATA_DIR" --output-dir "$ONLINE_DIR" \
    --checkpoint "$CHECKPOINT" --code-root "$ROOT/experiments/flash_van" \
    --physical-gpu "$gpu" --shard "$shard" --nshards 2 >"$log" 2>&1
}

run_gpu_shard "$GPU_A" pilot 0 "$ONLINE_DIR/logs/pilot_0.log" & PID_A=$!
run_gpu_shard "$GPU_B" pilot 1 "$ONLINE_DIR/logs/pilot_1.log" & PID_B=$!
wait "$PID_A"
wait "$PID_B"

CUDA_VISIBLE_DEVICES='' "$PYTHON" -u "$SCRIPT" mergepilot --nshards 2 \
  --data-dir "$DATA_DIR" --output-dir "$ONLINE_DIR" >"$ONLINE_DIR/logs/mergepilot.log" 2>&1
CUDA_VISIBLE_DEVICES='' "$PYTHON" -u "$SCRIPT" weights \
  --data-dir "$DATA_DIR" --output-dir "$ONLINE_DIR" >"$ONLINE_DIR/logs/fresh_weights.log" 2>&1

run_gpu_shard "$GPU_A" sample 0 "$ONLINE_DIR/logs/sample_0.log" & PID_A=$!
run_gpu_shard "$GPU_B" sample 1 "$ONLINE_DIR/logs/sample_1.log" & PID_B=$!
wait "$PID_A"
wait "$PID_B"

CUDA_VISIBLE_DEVICES='' "$PYTHON" -u "$SCRIPT" bootstrap \
  --data-dir "$DATA_DIR" --output-dir "$ONLINE_DIR" >"$ONLINE_DIR/logs/bootstrap.log" 2>&1
CUDA_VISIBLE_DEVICES='' "$PYTHON" -u "$RENDER" \
  --data-dir "$DATA_DIR" --output-dir "$ONLINE_DIR" --figure-dir "$FIGURE_DIR" \
  >"$ONLINE_DIR/logs/render.log" 2>&1

echo "m0=200 experiment, 400-replicate bootstrap, and Fig. 3 rendering complete."
