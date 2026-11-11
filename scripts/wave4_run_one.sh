#!/bin/bash
# Wave 4 (decision #7): run ONE v6 benchmark replicate with GPU-utilization sampling.
# Usage: scripts/wave4_run_one.sh <policy-cli-name> [sample_gpu: yes|no]
# Canonical v5 Phase-C flags (scripts/run_experiments.sh) are replicated exactly:
#   label=seed, episodes=100, max_steps=500, batch=2048, warmup_batch=256,
#   num_envs=32, buffer=100000, backend=cuda, trace=NWChem-64_combined,
#   seed=42, noise=0.0, cache_fraction=0.25
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root

POLICY="$1"
SAMPLE_GPU="${2:-yes}"
SEED=42
NOISE=0.0
FRAC=0.25
TRACE="recorder-csv/NWChem-64_combined.csv"
TRACE_NAME="NWChem-64_combined"
LOG="logs-v6/experiments/seed_${POLICY}_${TRACE_NAME}_seed${SEED}_noise0.0_frac${FRAC}.log"
GPULOG="logs-v6/experiments/gpuutil_seed_${POLICY}_${TRACE_NAME}_seed${SEED}_noise0.0_frac${FRAC}.csv"
SUMMARY="logs-v6/experiments/summary_${POLICY}.txt"

BIN=target/release/train_model
[ -x "$BIN" ] || { echo "FATAL: $BIN missing (build first)"; exit 2; }

echo "=== wave4 run: policy=$POLICY gpu_sampling=$SAMPLE_GPU ===" | tee "$SUMMARY"
date -Is | tee -a "$SUMMARY"

if [ "$SAMPLE_GPU" = "yes" ]; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 1 > "$GPULOG" 2>&1 &
    GPUPID=$!
    echo "GPU sampler PID=$GPUPID -> $GPULOG" | tee -a "$SUMMARY"
fi

START=$(date +%s)
set +e
"$BIN" \
  --model "$POLICY" --config config/tiers.toml \
  --label seed \
  --episodes 100 --max-steps 500 \
  --batch-size 2048 --warmup-batch-size 256 \
  --num-envs 32 --buffer-capacity 100000 \
  --backend cuda \
  --trace-file "$TRACE" \
  --seed "$SEED" --noise-std "$NOISE" --cache-fraction "$FRAC" \
  2>&1 | tee "$LOG"
EXIT=${PIPESTATUS[0]}
END=$(date +%s)

if [ "$SAMPLE_GPU" = "yes" ]; then
    kill "$GPUPID" 2>/dev/null
    wait "$GPUPID" 2>/dev/null
fi

DUR=$((END-START))
{
  echo "EXIT_CODE=$EXIT"
  echo "WALL_SECS=$DUR"
  echo "--- throughput / results / checkpoint lines ---"
  grep -E "Throughput|Elapsed time|\[RESULTS\]|\[CHECKPOINT\] Final" "$LOG" || true
} | tee -a "$SUMMARY"
date -Is | tee -a "$SUMMARY"
exit $EXIT
