#!/bin/bash
# ============================================================================
# collect_v7.sh — v7 benchmark-collection runner for eris-v2.0-rc
#
# Runs the canonical 65-replicate matrix for the CUDA backend on
# recorder-csv/NWChem-64_combined.csv:
#   * SEED group:  7 policies × 5 seeds,  --label seed,  --noise-std 0.0
#   * NOISE group: 6 policies × 5 σ,      --label noise, --seed 42
#
# Outputs:
#   results-cuda-v7/<label>/    — validated JSON result files
#   logs-v7/experiments/      — per-run logs + optional GPU-utilization CSVs
#   results-cuda-v7/RESULTS.md — checkpoint ledger
#
# Determinism acceptance constants (seed 42, NWChem-64_combined, frac 0.25):
#   tiered-lru  0.07272727272727272
#   cacheus     0.06636363636363636
#   rlcm        0.23683636363636362
#   total_reads trio    = 27500
#   total_reads coord   = 35200
#
# v6 throughput baselines (steps/s, ±20% soft sanity):
#   dqn      3705.78
#   bandit   5157.83
#   catcher  3538.68
#   metis-v2 2272.82
# ============================================================================

set -euo pipefail

# ----------------------------------------------------------------------------
# Config — env-overridable
# ----------------------------------------------------------------------------
POLICIES_COORDINATOR="${POLICIES_COORDINATOR:-dqn bandit catcher metis-v2}"
POLICIES_LIGHT="${POLICIES_LIGHT:-rlcm cacheus lru}"
read -ra SEEDS    <<< "${SEEDS:-42 123 456 789 1024}"
read -ra NOISE_LEVELS <<< "${NOISE_LEVELS:-0.0 0.05 0.10 0.20 0.50}"
TRACE="${TRACE:-recorder-csv/NWChem-64_combined.csv}"
FRAC="${FRAC:-0.25}"

LOGDIR="${LOGDIR:-logs-v7/experiments}"
RESDIR="${RESDIR:-results-cuda-v7}"
RESULTS_MD="${RESULTS_MD:-$RESDIR/RESULTS.md}"
BIN="${BIN:-target/release/train_model}"
CUDA_HOME_VAL="${CUDA_HOME_VAL:-/opt/cuda-12.6}"

# ----------------------------------------------------------------------------
# Derived constants
# ----------------------------------------------------------------------------
if [[ "$TRACE" != *.csv ]]; then
    echo "ERROR: TRACE must end in .csv (got $TRACE)" >&2
    exit 1
fi
TRACE_NAME=$(basename "$TRACE" .csv)
FRAC_FMT=$(printf "%.2f" "$FRAC")
FRAC_SUFFIX=$(python3 -c "print('' if abs(float('$FRAC')-1.0) < 1e-9 else '_frac{:.2f}'.format(float('$FRAC')))" 2>/dev/null || printf "_frac%s" "$FRAC_FMT")

read -ra COORDINATOR_POLICIES <<< "$POLICIES_COORDINATOR"
read -ra LIGHT_POLICIES       <<< "$POLICIES_LIGHT"
ALL_POLICIES=("${COORDINATOR_POLICIES[@]}" "${LIGHT_POLICIES[@]}")
NOISE_POLICIES=("${COORDINATOR_POLICIES[@]}" rlcm cacheus)   # lru excluded per protocol

# ----------------------------------------------------------------------------
# Args / mode defaults
# ----------------------------------------------------------------------------
DRYRUN=0
LIST=0
RESUME=1   # default ON

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run the v7 65-replicate benchmark collection.

Options:
  --dry-run      Print every planned command and its completion-check verdict;
                 do not execute anything.
  --list         Print the 65 canonical identities and exit.
  --resume       Skip identities already complete (default ON).
  --no-resume    Re-run all identities regardless of existing artifacts.
  -h, --help     Show this help text.

Environment overrides (defaults shown):
  POLICIES_COORDINATOR="$POLICIES_COORDINATOR"
  POLICIES_LIGHT="$POLICIES_LIGHT"
  SEEDS="${SEEDS[*]}"
  NOISE_LEVELS="${NOISE_LEVELS[*]}"
  TRACE="$TRACE"
  FRAC="$FRAC"
  LOGDIR="$LOGDIR"
  RESDIR="$RESDIR"
  RESULTS_MD="$RESULTS_MD"
  BIN="$BIN"
  CUDA_HOME_VAL="$CUDA_HOME_VAL"
EOF
    exit 0
}

for arg in "$@"; do
    case "$arg" in
        --dry-run)   DRYRUN=1 ;;
        --list)      LIST=1 ;;
        --resume)    RESUME=1 ;;
        --no-resume) RESUME=0 ;;
        -h|--help)   usage ;;
        --*)         echo "ERROR: unknown option $arg" >&2; exit 1 ;;
    esac
done

display_name() {
    local policy="$1"
    if [[ "$policy" == "lru" ]]; then
        echo "tiered-lru"
    else
        echo "$policy"
    fi
}

is_coordinator() {
    local p="$1"
    for c in "${COORDINATOR_POLICIES[@]}"; do
        [[ "$c" == "$p" ]] && return 0
    done
    return 1
}

json_path() {
    local label="$1" display="$2" seed="$3" noise_json="$4"
    printf "%s/%s/%s_%s_seed%s_noise%s%s.json" \
        "$RESDIR" "$label" "$display" "$TRACE_NAME" "$seed" "$noise_json" "$FRAC_SUFFIX"
}

source_json_path() {
    local label="$1" display="$2" seed="$3" noise_json="$4"
    printf "results/experiments/%s/%s_%s_seed%s_noise%s%s.json" \
        "$label" "$display" "$TRACE_NAME" "$seed" "$noise_json" "$FRAC_SUFFIX"
}

log_path() {
    local label="$1" policy="$2" seed="$3" noise="$4"
    printf "%s/%s_%s_%s_seed%s_noise%s_frac%s.log" \
        "$LOGDIR" "$label" "$policy" "$TRACE_NAME" "$seed" "$noise" "$FRAC"
}

gpu_csv_path() {
    local label="$1" policy="$2" seed="$3" noise="$4"
    printf "%s/gpuutil_%s_%s_%s_seed%s_noise%s.csv" \
        "$LOGDIR" "$label" "$policy" "$TRACE_NAME" "$seed" "$noise"
}

validate_json() {
    local path="$1"
    python3 - "$path" <<'PY'
import json,sys,os
p=sys.argv[1]
if not os.path.exists(p):
    sys.exit(1)
try:
    with open(p) as f:
        d=json.load(f)
except Exception:
    sys.exit(1)
hr=d.get("cache_hit_rate")
if hr is None or (isinstance(hr, float) and hr != hr):  # NaN guard
    sys.exit(1)
print(hr)
PY
}

is_complete() {
    local label="$1" policy="$2" seed="$3" noise="$4" noise_json="$5"
    local display log json
    display=$(display_name "$policy")
    log=$(log_path "$label" "$policy" "$seed" "$noise")
    json=$(json_path "$label" "$display" "$seed" "$noise_json")

    [[ -f "$json" ]] || return 1
    validate_json "$json" >/dev/null 2>&1 || return 1
    [[ -f "$log" ]] || return 1
    grep -q "Training complete" "$log" || return 1
    ! grep -qi "panicked" "$log"
}

enumerate_identities() {
    local policy seed noise noise_json

    # SEED group: 7 policies × 5 seeds, noise 0.0, label seed
    for policy in "${ALL_POLICIES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            noise_json=$(printf "%.2f" 0.0)
            printf "%s\t%s\t%s\t%s\t%s\n" seed "$policy" "$seed" "0.0" "$noise_json"
        done
    done

    # NOISE group: 6 policies × 5 σ, seed 42, label noise
    for policy in "${NOISE_POLICIES[@]}"; do
        for noise in "${NOISE_LEVELS[@]}"; do
            noise_json=$(printf "%.2f" "$noise")
            printf "%s\t%s\t%s\t%s\t%s\n" noise "$policy" 42 "$noise" "$noise_json"
        done
    done
}

append_checkpoint() {
    local status="$1" label="$2" policy="$3" seed="$4" noise="$5"
    local exit_code="$6" duration="$7" hit_rate="$8" json_path_out="$9" gpu_csv="${10}"
    local gpu_lines="${11}" throughput="${12}"

    mkdir -p "$RESDIR"
    if [[ ! -f "$RESULTS_MD" ]]; then
        cat > "$RESULTS_MD" <<'HDR'
# v7 Benchmark Collection — RESULTS.md

Checkpoint ledger generated by `scripts/collect_v7.sh`.

| status | label | policy | seed | noise | exit | wall(s) | hit_rate | json | gpu_csv(lines) | throughput |
| ------ | ----- | ------ | ---- | ----- | ---- | ------- | -------- | ---- | -------------- | ---------- |
HDR
    fi

    printf "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s(%s) | %s |\n" \
        "$status" "$label" "$policy" "$seed" "$noise" "$exit_code" "$duration" \
        "$hit_rate" "$json_path_out" "$gpu_csv" "$gpu_lines" "$throughput" >> "$RESULTS_MD"
}

run_one() {
    local label="$1" policy="$2" seed="$3" noise="$4" noise_json="$5"
    local display log source_json dest_json gpu_csv
    local GPUPID="" start end exit_code dur throughput_line hit_rate gpu_lines

    display=$(display_name "$policy")
    log=$(log_path "$label" "$policy" "$seed" "$noise")
    source_json=$(source_json_path "$label" "$display" "$seed" "$noise_json")
    dest_json=$(json_path "$label" "$display" "$seed" "$noise_json")
    gpu_csv=$(gpu_csv_path "$label" "$policy" "$seed" "$noise")

    mkdir -p "$LOGDIR" "$(dirname "$dest_json")"

    # Signal-path backstop while run_one is on the stack; normal cleanup is eager.
    trap 'if [[ -n "${GPUPID:-}" && "$GPUPID" =~ ^[0-9]+$ && "$GPUPID" -ne 0 ]]; then kill "$GPUPID" 2>/dev/null || true; wait "$GPUPID" 2>/dev/null || true; fi' EXIT INT TERM

    echo "=== v7 run: label=$label policy=$policy seed=$seed noise=$noise ==="

    # Start GPU sampler only for the four coordinator policies.
    if is_coordinator "$policy"; then
        nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 1 > "$gpu_csv" 2>&1 &
        GPUPID=$!
        echo "GPU sampler PID=$GPUPID -> $gpu_csv"
    fi

    start=$(date +%s)
    set +e
    CUDA_HOME="$CUDA_HOME_VAL" "$BIN" \
        --model "$policy" \
        --backend cuda \
        --episodes 100 \
        --max-steps 500 \
        --num-envs 32 \
        --batch-size 2048 \
        --warmup-batch-size 256 \
        --buffer-capacity 100000 \
        --learning-rate 0.0001 \
        --cache-fraction "$FRAC" \
        --trace-file "$TRACE" \
        --seed "$seed" \
        --noise-std "$noise" \
        --label "$label" \
        > "$log" 2>&1
    exit_code=$?
    set -e
    end=$(date +%s)

    # Trap handles sampler cleanup on exit; also clean up eagerly here.
    if [[ -n "${GPUPID:-}" && "$GPUPID" =~ ^[0-9]+$ && "$GPUPID" -ne 0 ]]; then
        kill "$GPUPID" 2>/dev/null || true
        wait "$GPUPID" 2>/dev/null || true
    fi

    dur=$((end - start))
    throughput_line=$(grep -E "Throughput|steps/sec" "$log" 2>/dev/null | head -n1 || true)
    [[ -z "$throughput_line" ]] && throughput_line="N/A"

    gpu_lines=0
    if [[ -f "$gpu_csv" ]]; then
        gpu_lines=$(wc -l < "$gpu_csv" | tr -d ' ')
    fi

    if [[ $exit_code -ne 0 ]]; then
        append_checkpoint "FAIL" "$label" "$policy" "$seed" "$noise" "$exit_code" "$dur" "N/A" "${source_json:--}" "$gpu_csv" "$gpu_lines" "$throughput_line"
        echo "FAIL: non-zero exit ($exit_code) for $label/$policy seed=$seed noise=$noise"
        return 1
    fi

    if ! grep -q "Training complete" "$log" || grep -qi "panicked" "$log"; then
        append_checkpoint "FAIL" "$label" "$policy" "$seed" "$noise" "$exit_code" "$dur" "N/A" "${source_json:--}" "$gpu_csv" "$gpu_lines" "$throughput_line"
        echo "FAIL: missing 'Training complete' or panicked log for $label/$policy seed=$seed noise=$noise"
        return 1
    fi

    if [[ ! -f "$source_json" ]]; then
        append_checkpoint "FAIL" "$label" "$policy" "$seed" "$noise" "$exit_code" "$dur" "N/A" "${source_json:--}" "$gpu_csv" "$gpu_lines" "$throughput_line"
        echo "FAIL: result JSON not found at $source_json"
        return 1
    fi

    if ! hit_rate=$(validate_json "$source_json" 2>/dev/null); then
        append_checkpoint "FAIL" "$label" "$policy" "$seed" "$noise" "$exit_code" "$dur" "N/A" "${source_json:--}" "$gpu_csv" "$gpu_lines" "$throughput_line"
        echo "FAIL: result JSON invalid or cache_hit_rate null at $source_json"
        return 1
    fi

    cp "$source_json" "$dest_json"
    append_checkpoint "OK" "$label" "$policy" "$seed" "$noise" "$exit_code" "$dur" "$hit_rate" "$dest_json" "$gpu_csv" "$gpu_lines" "$throughput_line"
    echo "OK: $label/$policy seed=$seed noise=$noise -> $dest_json (hit_rate=$hit_rate)"
    return 0
}

print_identity() {
    local label policy seed noise noise_json
    IFS=$'\t' read -r label policy seed noise noise_json <<< "$1"
    local display
    display=$(display_name "$policy")
    printf "%-5s %-10s seed=%-4s noise=%-5s -> json=%s\n" \
        "$label" "$policy" "$seed" "$noise" "$(json_path "$label" "$display" "$seed" "$noise_json")"
}

# ----------------------------------------------------------------------------
# --list mode
# ----------------------------------------------------------------------------
if [[ $LIST -eq 1 ]]; then
    enumerate_identities | while IFS=$'\t' read -r identity; do
        print_identity "$identity"
    done
    exit 0
fi

# ----------------------------------------------------------------------------
# --dry-run mode
# ----------------------------------------------------------------------------
if [[ $DRYRUN -eq 1 ]]; then
    echo "DRY-RUN: planned commands (resume=$RESUME)"
    enumerate_identities | while IFS=$'\t' read -r label policy seed noise noise_json; do
        local_status="run"
        if [[ $RESUME -eq 1 ]] && is_complete "$label" "$policy" "$seed" "$noise" "$noise_json"; then
            local_status="skip (complete)"
        fi
        echo "[$local_status] CUDA_HOME=$CUDA_HOME_VAL $BIN --model $policy --backend cuda --episodes 100 --max-steps 500 --num-envs 32 --batch-size 2048 --warmup-batch-size 256 --buffer-capacity 100000 --learning-rate 0.0001 --cache-fraction $FRAC --trace-file $TRACE --seed $seed --noise-std $noise --label $label"
    done
    exit 0
fi

# ----------------------------------------------------------------------------
# Normal collection mode
# ----------------------------------------------------------------------------
if [[ ! -x "$BIN" ]]; then
    echo "FATAL: binary not found or not executable: $BIN" >&2
    exit 2
fi

mkdir -p "$LOGDIR" "$RESDIR"

TOTAL=0
RUN=0
SKIP=0
FAIL=0

while IFS=$'\t' read -r label policy seed noise noise_json; do
    TOTAL=$((TOTAL + 1))

    if [[ $RESUME -eq 1 ]] && is_complete "$label" "$policy" "$seed" "$noise" "$noise_json"; then
        echo "SKIP (complete): $label/$policy seed=$seed noise=$noise"
        SKIP=$((SKIP + 1))
        continue
    fi

    RUN=$((RUN + 1))
    attempt=1
    max_attempts=2
    success=0
    while [[ $attempt -le $max_attempts ]]; do
        if run_one "$label" "$policy" "$seed" "$noise" "$noise_json"; then
            success=1
            break
        fi
        echo "FAIL attempt $attempt/$max_attempts for $label/$policy seed=$seed noise=$noise"
        if [[ $attempt -eq $max_attempts ]]; then
            echo "FATAL: two consecutive failures for $label/$policy seed=$seed noise=$noise — aborting collection" >&2
            exit 3
        fi
        FAIL=$((FAIL + 1))
        attempt=$((attempt + 1))
    done
    if [[ $success -eq 0 ]]; then
        # Should not reach here because we abort above, but keep for clarity.
        exit 3
    fi
done < <(enumerate_identities)

echo ""
echo "v7 collection complete."
echo "  Total identities: $TOTAL"
echo "  Skipped (resume): $SKIP"
echo "  Executed:         $RUN"
echo "  Final failures:   $FAIL"
echo "  Logs:   $LOGDIR/"
echo "  JSON:   $RESDIR/"
echo "  Ledger: $RESULTS_MD"
exit 0
