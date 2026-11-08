#!/bin/bash
# ============================================================================
# Eris Experiment Runner Script
# 
# Runs R1 experiments for the paper in PRIORITY ORDER:
#
# Priority 1: 5x runs with error bars (R1, R4) - HIGH impact
# Priority 2: Per-tier hit rates (R1) - HIGH impact  
# Priority 3: Accuracy degradation (R1) - MEDIUM impact
# Priority 4: Multi-trace training (R1) - MEDIUM impact
# Priority 5: Tiered-LRU baseline (R1) - MEDIUM impact
#
# Note: R2/R4 DiskSim comparison is BLOCKED (needs real DiskSim installed)
#
# Usage:
#   ./scripts/run_experiments.sh [experiment_name]
#   ./scripts/run_experiments.sh all          # Run all in priority order
#   ./scripts/run_experiments.sh seeds        # Priority 1: 5x runs
#   ./scripts/run_experiments.sh hitrates     # Priority 2: Per-tier hit rates
#   ./scripts/run_experiments.sh noise        # Priority 3: Accuracy degradation
#   ./scripts/run_experiments.sh multitrace   # Priority 4: Multi-trace training
#   ./scripts/run_experiments.sh baseline     # Priority 5: Tiered-LRU baseline
# ============================================================================

set -euo pipefail

# ============================================================================
# Configuration
# ============================================================================

# Backend: CUDA for GPU training
BACKEND="cuda"
FEATURES="cuda"

# Training hyperparameters
EPISODES=100
MAX_STEPS=500
BATCH_SIZE=2048
WARMUP_BATCH_SIZE=256
NUM_ENVS=32
BUFFER_CAPACITY=100000

# Seeds for 5x runs with error bars
SEEDS=(42 123 456 789 1024)

# Noise levels for accuracy degradation (0%, 5%, 10%, 20%, 50%)
NOISE_LEVELS=(0.0 0.05 0.10 0.20 0.50)

# Cache fraction: cache capacity as fraction of dataset size (1.0 = no scaling)
# Cache tiers T0..T2 are scaled so their total = fraction x dataset size; HDD/tape are fixed backend.
CACHE_FRACTION="${CACHE_FRACTION:-1.0}"

# Traces for multi-trace experiments
TRACES=(
    "recorder-csv/NWChem-64_combined.csv"
    "recorder-csv/LAMMPS_combined.csv"
    # GTC excluded: dataset 27KB — sub-capacity at frac 0.25 (nothing fits any tier)
    "recorder-csv/Chombo_combined.csv"
    "recorder-csv/GAMESS_combined.csv"
    "recorder-csv/LBANN_combined.csv"
    "recorder-csv/Nek5000_combined.csv"
    "recorder-csv/ParaDiS_combined.csv"
    "recorder-csv/pF3D_combined.csv"
)

# Policies to test (env-overridable for targeted re-runs, e.g.:
#   POLICIES="catcher bandit" ./scripts/run_experiments.sh seeds
# All paper policies (metis-v2 0-episodes bug fixed: budget fix + fused rewrite)
# Light-loop family (rlcm, cacheus, lru) runs the same 100x500 single-env light loop:
#   POLICIES="rlcm cacheus lru" ./scripts/run_experiments.sh seeds
POLICIES=(${POLICIES:-"metis-v2 dqn catcher bandit"})

# Normalize + validate: split on whitespace (defends against any quoting of
# POLICIES), drop empties, and fail fast on unknown policy names (a bad value
# previously reached --model after a 15-min build and killed the collection).
read -ra POLICIES <<< "${POLICIES[*]}"
VALID_POLICIES="metis metis-v2 cacheus catcher dqn bandit lru rlcm"
for p in "${POLICIES[@]}"; do
    if [[ ! " $VALID_POLICIES " == *" $p "* ]]; then
        echo "ERROR: invalid policy '$p' in POLICIES. Valid: $VALID_POLICIES" >&2
        echo "       Invoke as: POLICIES=\"catcher bandit\" ./scripts/run_experiments.sh seeds" >&2
        exit 1
    fi
done
if [[ ${#POLICIES[@]} -eq 0 ]]; then
    echo "ERROR: POLICIES is empty after normalization" >&2
    exit 1
fi

# Output directories
RESULTS_DIR="results/experiments"
LOG_DIR="logs/experiments"
mkdir -p "$RESULTS_DIR" "$LOG_DIR"

# ============================================================================
# Helper Functions
# ============================================================================

timestamp() {
    date +"%Y%m%d_%H%M%S"
}

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/experiments.log"
}

run_train() {
    local policy=$1
    local trace=$2
    local seed=$3
    local noise=$4
    local output_dir=$5
    local label=$6
    
    local trace_name=$(basename "$trace" .csv)
    local log_file="$LOG_DIR/${label}_${policy}_${trace_name}_seed${seed}_noise${noise}_frac${CACHE_FRACTION}.log"
    
    log "Running: $label | policy=$policy | trace=$trace_name | seed=$seed | noise=$noise | frac=$CACHE_FRACTION"
    
    # NOTE (review WP-4.1): the binary writes its JSON into
    # results/experiments/$label/ itself; $output_dir is kept for
    # script-level compatibility.
    mkdir -p "$output_dir"
    
    cargo run --release --bin train_model --features $FEATURES -- \
        --model "$policy" --config config/tiers.toml \
        --label "$label" \
        --episodes $EPISODES \
        --max-steps $MAX_STEPS \
        --batch-size $BATCH_SIZE \
        --warmup-batch-size $WARMUP_BATCH_SIZE \
        --num-envs $NUM_ENVS \
        --buffer-capacity $BUFFER_CAPACITY \
        --backend $BACKEND \
        --trace-file "$trace" \
        --seed $seed \
        --noise-std $noise \
        --cache-fraction $CACHE_FRACTION \
        2>&1 | tee "$log_file"
    
    log "Completed: $label (log: $log_file)"
}

# ============================================================================
# Priority 1: R1 5x Runs with Error Bars
# ============================================================================
run_seeds_experiment() {
    log "========================================"
    log "PRIORITY 1: R1 5x Runs with Error Bars"
    log "========================================"
    
    local trace="recorder-csv/NWChem-64_combined.csv"
    local noise=0.0
    
    for policy in "${POLICIES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            run_train "$policy" "$trace" "$seed" "$noise" \
                "$RESULTS_DIR/seeds" \
                "seed"
        done
    done
    
    log "Priority 1 complete!"
}

# ============================================================================
# Priority 2: R1 Per-Tier Hit Rates
# ============================================================================
run_hitrates_experiment() {
    log "========================================"
    log "PRIORITY 2: R1 Per-Tier Hit Rates"
    log "========================================"
    
    local trace="recorder-csv/NWChem-64_combined.csv"
    local seed=42
    local noise=0.0
    
    for policy in "${POLICIES[@]}"; do
        run_train "$policy" "$trace" "$seed" "$noise" \
            "$RESULTS_DIR/hitrates" \
            "hitrates"
    done
    
    log "Priority 2 complete!"
}

# ============================================================================
# Priority 3: R1 Accuracy Degradation (Noise Injection)
# ============================================================================
run_noise_experiment() {
    log "========================================"
    log "PRIORITY 3: R1 Accuracy Degradation"
    log "========================================"
    
    local trace="recorder-csv/NWChem-64_combined.csv"
    local seed=42
    
    for policy in "${POLICIES[@]}"; do
        for noise in "${NOISE_LEVELS[@]}"; do
            run_train "$policy" "$trace" "$seed" "$noise" \
                "$RESULTS_DIR/noise" \
                "noise"
        done
    done
    
    log "Priority 3 complete!"
}

# ============================================================================
# Priority 4: R1 Multi-Trace Training
# ============================================================================
run_multitrace_experiment() {
    log "========================================"
    log "PRIORITY 4: R1 Multi-Trace Training"
    log "========================================"
    
    local seed=42
    local noise=0.0
    
    for policy in "${POLICIES[@]}"; do
        for trace in "${TRACES[@]}"; do
            run_train "$policy" "$trace" "$seed" "$noise" \
                "$RESULTS_DIR/multitrace" \
                "multitrace"
        done
    done
    
    log "Priority 4 complete!"
}

# ============================================================================
# Priority 5: R1 Tiered-LRU Baseline
# ============================================================================
run_baseline_experiment() {
    log "========================================"
    log "PRIORITY 5: R1 Tiered-LRU Baseline (all traces)"
    log "========================================"
    
    local seed=42
    local noise=0.0
    
    # LRU baseline via dedicated tiered-lru model type
    for trace in "${TRACES[@]}"; do
        run_train "lru" "$trace" "$seed" "$noise" \
            "$RESULTS_DIR/baseline" \
            "baseline_lru"
    done
    
    log "Priority 5 complete!"
}

# ============================================================================
# Main
# ============================================================================
main() {
    local experiment=${1:-all}
    
    log "Eris Experiment Runner - Starting"
    log "Backend: $BACKEND"
    log "Features: $FEATURES"
    log "Cache fraction: $CACHE_FRACTION"
    log "Experiment: $experiment"
    log ""

    case "$experiment" in
        all)
            run_seeds_experiment
            run_hitrates_experiment
            run_noise_experiment
            run_multitrace_experiment
            run_baseline_experiment
            ;;
        seeds)
            run_seeds_experiment
            ;;
        hitrates)
            run_hitrates_experiment
            ;;
        noise)
            run_noise_experiment
            ;;
        multitrace)
            run_multitrace_experiment
            ;;
        baseline)
            run_baseline_experiment
            ;;
        *)
            echo "Unknown experiment: $experiment"
            echo "Usage: $0 [all|seeds|hitrates|noise|multitrace|baseline]"
            exit 1
            ;;
    esac
    
    log ""
    log "All experiments complete!"
    log "Results in: $RESULTS_DIR/"
    log "Logs in: $LOG_DIR/"
}

main "$@"
