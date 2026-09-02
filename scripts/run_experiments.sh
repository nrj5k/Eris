#!/bin/bash
# ============================================================================
# Eris Experiment Runner Script
# 
# Runs all R1/R2/R4 experiments for the paper:
# - R1: Accuracy degradation (inject noise into latencies)
# - R1: Per-tier hit rates
# - R1: 5x runs with error bars
# - R1: Multi-trace training (HACC, LAMMPS, etc.)
# - R1: Tiered-LRU baseline
# - R2/R4: DiskSim throughput comparison
#
# Usage:
#   ./scripts/run_experiments.sh [experiment_name]
#   ./scripts/run_experiments.sh all          # Run all experiments
#   ./scripts/run_experiments.sh noise        # Run noise injection only
#   ./scripts/run_experiments.sh multitrace   # Run multi-trace only
#   ./scripts/run_experiments.sh seed         # Run 5x seed experiments only
#   ./scripts/run_experiments.sh baseline     # Run LRU baseline only
#   ./scripts/run_experiments.sh disksim      # Run DiskSim comparison only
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

# Traces for multi-trace experiments
TRACES=(
    "recorder-csv/NWChem-64_combined.csv"
    "recorder-csv/LAMMPS_combined.csv"
    "recorder-csv/GTC_combined.csv"
    "recorder-csv/Chombo_combined.csv"
    "recorder-csv/GAMESS_combined.csv"
    "recorder-csv/LBANN_combined.csv"
    "recorder-csv/Nek5000_combined.csv"
    "recorder-csv/ParaDiS_combined.csv"
    "recorder-csv/pF3D_combined.csv"
)

# Policies to test
POLICIES=("metis-v2" "dqn" "catcher")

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
    local log_file="$LOG_DIR/${label}_${policy}_${trace_name}_seed${seed}_noise${noise}.log"
    
    log "Running: $label | policy=$policy | trace=$trace_name | seed=$seed | noise=$noise"
    
    mkdir -p "$output_dir"
    
    cargo run --release --bin train_model --features $FEATURES -- \
        --model "$policy" \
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
        2>&1 | tee "$log_file"
    
    log "Completed: $label (log: $log_file)"
}

run_disksim() {
    local trace=$1
    local policy=${2:-lru}
    local output_dir=$3
    
    local trace_name=$(basename "$trace" .csv)
    local log_file="$LOG_DIR/disksim_${policy}_${trace_name}.log"
    
    log "Running DiskSim: policy=$policy | trace=$trace_name"
    
    mkdir -p "$output_dir"
    
    cargo run --release --bin disksim_benchmark --features $FEATURES -- \
        --trace-file "$trace" \
        --policy "$policy" \
        --steps 10000 \
        --output "$output_dir" \
        2>&1 | tee "$log_file"
    
    log "Completed DiskSim (log: $log_file)"
}

# ============================================================================
# Experiment 1: R1 Accuracy Degradation (Noise Injection)
# ============================================================================
run_noise_experiment() {
    log "========================================"
    log "EXPERIMENT 1: R1 Accuracy Degradation"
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
    
    log "Experiment 1 complete!"
}

# ============================================================================
# Experiment 2+3: R1 5x Runs with Error Bars (also captures per-tier hit rates)
# ============================================================================
run_seed_experiment() {
    log "========================================"
    log "EXPERIMENT 2+3: R1 5x Runs with Error Bars"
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
    
    log "Experiment 2+3 complete!"
}

# ============================================================================
# Experiment 4: R1 Multi-Trace Training
# ============================================================================
run_multitrace_experiment() {
    log "========================================"
    log "EXPERIMENT 4: R1 Multi-Trace Training"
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
    
    log "Experiment 4 complete!"
}

# ============================================================================
# Experiment 5: R1 Tiered-LRU Baseline
# ============================================================================
run_baseline_experiment() {
    log "========================================"
    log "EXPERIMENT 5: R1 Tiered-LRU Baseline"
    log "========================================"
    
    local seed=42
    local noise=0.0
    local trace="recorder-csv/NWChem-64_combined.csv"
    
    # Run LRU baseline (using bandit model type as placeholder for LRU)
    # TODO: Add lru to ModelType enum in train_model.rs
    run_train "bandit" "$trace" "$seed" "$noise" \
        "$RESULTS_DIR/baseline" \
        "baseline_lru"
    
    # Also run DiskSim LRU for comparison
    run_disksim "$trace" "lru" "$RESULTS_DIR/baseline"
    
    log "Experiment 5 complete!"
}

# ============================================================================
# Experiment 6: R2/R4 DiskSim Throughput Comparison
# ============================================================================
run_disksim_experiment() {
    log "========================================"
    log "EXPERIMENT 6: R2/R4 DiskSim Throughput Comparison"
    log "========================================"
    
    for trace in "${TRACES[@]}"; do
        run_disksim "$trace" "lru" "$RESULTS_DIR/disksim"
        run_disksim "$trace" "fifo" "$RESULTS_DIR/disksim"
        run_disksim "$trace" "random" "$RESULTS_DIR/disksim"
    done
    
    log "Experiment 6 complete!"
}

# ============================================================================
# Main
# ============================================================================
main() {
    local experiment=${1:-all}
    
    log "Eris Experiment Runner - Starting"
    log "Backend: $BACKEND"
    log "Features: $FEATURES"
    log "Experiment: $experiment"
    log ""
    
    case "$experiment" in
        all)
            run_noise_experiment
            run_seed_experiment
            run_multitrace_experiment
            run_baseline_experiment
            run_disksim_experiment
            ;;
        noise)
            run_noise_experiment
            ;;
        seed|seeds)
            run_seed_experiment
            ;;
        multitrace)
            run_multitrace_experiment
            ;;
        baseline)
            run_baseline_experiment
            ;;
        disksim)
            run_disksim_experiment
            ;;
        *)
            echo "Unknown experiment: $experiment"
            echo "Usage: $0 [all|noise|seed|multitrace|baseline|disksim]"
            exit 1
            ;;
    esac
    
    log ""
    log "All experiments complete!"
    log "Results in: $RESULTS_DIR/"
    log "Logs in: $LOG_DIR/"
}

main "$@"
