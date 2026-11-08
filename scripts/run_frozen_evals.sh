#!/bin/bash
# ============================================================================
# Aneris camera-ready: frozen-weights evaluation (eris-side, CUDA)
#
# Pipeline: pretrain MetisV2 5 seeds on TRAIN_TRACE (family-A default cache
# fraction 1.0, NO --cache-fraction flag) -> preserve per-seed checkpoints ->
# frozen-evaluate each seed on UNSEEN workloads (--frozen --load-checkpoint;
# zero online updates; _frozen JSONs) -> extract per-seed overall hit rates.
#
# Usage:
#   ./scripts/run_frozen_evals.sh                 # full pipeline
#   ./scripts/run_frozen_evals.sh --skip-pretrain # use existing checkpoints
#   ./scripts/run_frozen_evals.sh --allow-missing # skip absent traces loudly
#   ./scripts/run_frozen_evals.sh --pretrain-only # just the 5 pretraining runs
# ============================================================================

set -euo pipefail

# ============================ CONFIG (edit here) ============================
TRAIN_TRACE="recorder-csv/NWChem-64_combined.csv"
WORKLOADS=(
  "LAMMPS|recorder-csv/LAMMPS_combined.csv"
  "HACC|recorder-csv/hacc_combined.csv"
  "KMEANS|recorder-csv/kmeans_combined.csv"
  "MONTAGE|recorder-csv/montage_combined.csv"
)
SEEDS=(42 123 456 789 1024)
BACKEND="cuda"
TRAIN_ARGS=(--episodes 100 --max-steps 500 --batch-size 2048 --warmup-batch-size 256 --num-envs 32 --buffer-capacity 100000)
LOG_DIR="logs/camera_ready"
OUT_CSV="results_frozen_summary.csv"
# ============================================================================

SKIP_PRETRAIN=0; ALLOW_MISSING=0; PRETRAIN_ONLY=0

# ============================ HELPERS =======================================
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
usage() {
  cat <<'EOF'
Usage: ./scripts/run_frozen_evals.sh [OPTIONS]

Options:
  --skip-pretrain   Skip pretraining; assume checkpoints/metis_v2_seed* exist.
  --allow-missing   Skip workload traces that are missing on disk.
  --pretrain-only   Run only the 5 pretraining seeds.
  -h, --help        Show this help message and exit.
EOF
}

# ============================ ARG PARSING ===================================
for arg in "$@"; do
  case "$arg" in
    --skip-pretrain) SKIP_PRETRAIN=1 ;;
    --allow-missing) ALLOW_MISSING=1 ;;
    --pretrain-only) PRETRAIN_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument '$arg'" >&2; usage >&2; exit 1 ;;
  esac
done
log "Flags: SKIP_PRETRAIN=$SKIP_PRETRAIN ALLOW_MISSING=$ALLOW_MISSING PRETRAIN_ONLY=$PRETRAIN_ONLY"

if [[ ! -f "Cargo.toml" ]]; then
  log "ERROR: must be run from the eris repository root"; exit 1
fi

# ============================ PRE-FLIGHT ====================================
log "======================================== PRE-FLIGHT"
mkdir -p "$LOG_DIR" results_frozen
if [[ ! -f "$TRAIN_TRACE" ]]; then
  log "ERROR: training trace not found: $TRAIN_TRACE"; exit 1
fi
log "[OK]   TRAIN_TRACE -> $TRAIN_TRACE"
log "Workload table:"
WORKLOADS_OK=(); MISSING=0
for entry in "${WORKLOADS[@]}"; do
  name="${entry%%|*}"; file="${entry#*|}"
  if [[ -f "$file" ]]; then
    size=$(stat -c%s "$file" 2>/dev/null || stat -f%z "$file" 2>/dev/null || echo "?")
    log "  [OK]   $name -> $file (${size} bytes)"
    # Read-structure pre-check (the LAMMPS lesson): a hit-rate metric is
    # only meaningful if the eval window actually contains reads.
    if [[ "$file" == *.csv ]]; then
      reads_total=$(grep -c ",read" "$file" || true)
      reads_window=$(head -501 "$file" | tail -500 | grep -c ",read" || true)
      if [[ "$reads_window" -eq 0 ]]; then
        log "  [WARN] $name: ZERO reads in the first 500 ops (trace total: ${reads_total} reads) — the hit-rate metric will be UNDEFINED at the standard window; a longer --max-steps eval window is required for meaningful hit rates (disclose any deviation from family-A)"
      else
        log "  [INFO] $name: ${reads_window}/500 reads in the eval window (trace total: ${reads_total})"
      fi
    else
      log "  [INFO] $name: read-structure check skipped (non-CSV trace)"
    fi
    WORKLOADS_OK+=("$entry")
  else
    log "  [MISS] $name -> $file"; MISSING=1
  fi
done
if [[ $MISSING -eq 1 ]]; then
  if [[ $ALLOW_MISSING -eq 0 ]]; then
    log "ERROR: one or more workload traces are missing."
    log "Drop the missing cluster captures into recorder-csv/ (the loader autodetects .csv and .pfw.gz), or re-run with --allow-missing to evaluate only the available workloads."
    exit 1
  else
    log "Continuing with ${#WORKLOADS_OK[@]} of ${#WORKLOADS[@]} workloads (missing ones SKIPPED, listed above)"
  fi
fi
if [[ $SKIP_PRETRAIN -eq 0 ]]; then
  for seed in "${SEEDS[@]}"; do
    if [[ -d "checkpoints/metis_v2_seed${seed}" ]]; then
      log "WARN: checkpoints/metis_v2_seed${seed} exists; pretrain will overwrite it (use --skip-pretrain to avoid overwriting)"
    fi
  done
fi

# ============================ BUILD =========================================
log "======================================== BUILD"
log "Building CUDA release binary (this may take ~10 minutes the first time)..."
cargo build -r -F cuda
log "Binary in use: $(ls -la --time-style=full-iso target/release/train_model | awk '{print $6, $7, $NF}')"
log "Feature set: defaults (wgpu, parallel, spirv) + cuda (additive via -F)"
log "Frozen-tooling sanity check..."
# NOTE: train_model --frozen intentionally exits 1 (the validation error).
# Under `set -o pipefail` a direct pipe would inherit that exit and false-negative,
# so capture the output first (neutralizing the intended exit) and grep the string.
sanity_output="$(./target/release/train_model --frozen 2>&1 || true)"
if ! grep -q "requires --load-checkpoint" <<< "$sanity_output"; then
  log "ERROR: frozen tooling not present — wrong commit?"
  log "Sanity output was:"
  echo "$sanity_output" | sed 's/^/    /'
  exit 1
fi
log "[OK] frozen tooling sanity check passed"

# ============================ PRETRAIN ======================================
if [[ $SKIP_PRETRAIN -eq 0 ]]; then
  log "======================================== PRETRAIN: 5 seeds on $TRAIN_TRACE"
  log "Note: these 5 runs double as a fresh family-A 5-seed Metis study (Ask-1 data)."
  for seed in "${SEEDS[@]}"; do
    log "--- Pretraining seed $seed ---"
    log_file="$LOG_DIR/pretrain_metis_seed${seed}.log"
    ./target/release/train_model --model metis-v2 --config config/tiers.toml \
      "${TRAIN_ARGS[@]}" --backend "$BACKEND" --trace-file "$TRAIN_TRACE" \
      --seed "$seed" --noise-std 0.0 2>&1 | tee "$log_file"
    grep -q "TIER-STATS] total_reads" "$log_file" || { log "!!! FATAL: no TIER-STATS in pretrain seed ${seed}"; exit 1; }
    rm -rf "checkpoints/metis_v2_seed${seed}"
    mv checkpoints/metis_v2_final "checkpoints/metis_v2_seed${seed}"
    rm -rf checkpoints/metis-v2_step_*
    log "[OK] preserved checkpoint -> checkpoints/metis_v2_seed${seed}"
  done
else
  log "Skipping pretraining (--skip-pretrain); using existing checkpoints/metis_v2_seed*"
fi

if [[ $PRETRAIN_ONLY -eq 1 ]]; then
  log "======================================== DONE (pretrain-only)"
  log "Pretraining complete. Frozen evals skipped by request."; exit 0
fi

# ============================ FROZEN EVALS ==================================
log "======================================== FROZEN EVALUATION"

# Era isolation (review WP-4.2a): the extraction step below globs every
# results/experiments/metis-v2_*_frozen.json ever written. Without this
# archive sweep, a re-run with --skip-pretrain after changing WORKLOADS or
# SEEDS would silently merge stale per-seed rows into the summary CSV —
# the same era-mixing class the logs-side pipeline guards against.
if compgen -G "results/experiments/metis-v2_*_frozen.json" > /dev/null; then
  run_id=$(date +%Y%m%d_%H%M%S)
  archive_dir="results/experiments/frozen_archive/pre-${run_id}"
  mkdir -p "$archive_dir"
  mv results/experiments/metis-v2_*_frozen.json "$archive_dir"/
  log "Archived previous frozen JSONs to $archive_dir (extraction only sweeps this run's files)"
fi

for entry in "${WORKLOADS_OK[@]}"; do
  name="${entry%%|*}"; file="${entry#*|}"
  for seed in "${SEEDS[@]}"; do
    checkpoint_dir="checkpoints/metis_v2_seed${seed}"
    [[ -d "$checkpoint_dir" ]] || { log "ERROR: checkpoint missing: $checkpoint_dir"; exit 1; }
    log "--- Frozen eval: workload=$name seed=$seed ---"
    log_file="$LOG_DIR/frozen_${name}_seed${seed}.log"
    ./target/release/train_model --model metis-v2 --config config/tiers.toml \
      "${TRAIN_ARGS[@]}" --backend "$BACKEND" --trace-file "$file" \
      --seed "$seed" --noise-std 0.0 --frozen --load-checkpoint "$checkpoint_dir" \
      2>&1 | tee "$log_file"
    grep -q "TIER-STATS] total_reads" "$log_file" || { log "!!! FATAL: no TIER-STATS in frozen eval $name seed ${seed}"; exit 1; }
    grep -q "FROZEN-EVAL] loaded checkpoint" "$log_file" || { log "!!! FATAL: no FROZEN-EVAL checkpoint-load marker in $name seed ${seed}"; exit 1; }
    log "[OK] frozen eval complete: $name seed $seed"
  done
done

# ============================ EXTRACTION ====================================
log "======================================== EXTRACTION"
log "Writing per-seed summary to $OUT_CSV"
python3 - <<'PYEOF'
import glob, json, re, statistics
from pathlib import Path
files=sorted(glob.glob("results/experiments/metis-v2_*_frozen.json"))
rows=[]
for path in files:
    d=json.load(open(path))
    w=Path(d.get("trace_file","")).stem or Path(path).stem
    rows.append({"workload":w,"seed":d.get("seed",-1),"frozen_overall_hit_rate":d.get("cache_hit_rate"),"episodes":d.get("episodes"),"total_reads":d.get("total_reads"),"dataset_size_bytes":d.get("dataset_size_bytes"),"not_found_reads":d.get("not_found_reads")})
with open("results_frozen_summary.csv","w") as f:
    f.write("workload,seed,frozen_overall_hit_rate,episodes,total_reads,dataset_size_bytes,not_found_reads\n")
    for r in rows: f.write(f"{r['workload']},{r['seed']},{r['frozen_overall_hit_rate']},{r['episodes']},{r['total_reads']},{r['dataset_size_bytes']},{r['not_found_reads']}\n")
print("\n=== Per-seed frozen overall hit rates ===")
print(f"{'workload':<16} {'seed':<6} {'hit_rate':<12} {'episodes':<10} {'total_reads':<14} {'dataset_bytes':<16} {'not_found':<12}")
for r in rows: print(f"{r['workload']:<16} {r['seed']:<6} {str(r['frozen_overall_hit_rate']):<12} {str(r['episodes']):<10} {str(r['total_reads']):<14} {str(r['dataset_size_bytes']):<16} {str(r['not_found_reads']):<12}")
print("\n=== Per-workload characterization (eris-side) ===")
print(f"{'workload':<16} {'ops_count':<14} {'dataset_gb':<14}")
by_workload={}
for r in rows: by_workload.setdefault(r["workload"],{"dataset_size_bytes":r["dataset_size_bytes"],"ops_count":None})
for w in sorted(by_workload):
    ops=None
    for log_path in sorted(glob.glob(f"logs/camera_ready/frozen_{w}_seed*.log")):
        text=open(log_path).read()
        m=re.search(r"Successfully loaded (\d+) blobs", text)
        if m:
            ops=int(m.group(1)); break
        rows_loaded=re.findall(r"Loaded (\d+) rows", text)
        if rows_loaded:
            ops=int(rows_loaded[-1])
            break
    ds=by_workload[w]["dataset_size_bytes"]; gb=f"{ds/(1024**3):.3f}" if ds is not None else "N/A"
    print(f"{w:<16} {str(ops):<14} {gb:<14}")
print("\n=== Per-workload frozen hit-rate statistics (5 seeds) ===")
print(f"{'workload':<16} {'n':<6} {'median':<12} {'stdev':<12}")
groups={}
for r in rows: groups.setdefault(r["workload"],[]).append(r["frozen_overall_hit_rate"])
for w,vals in sorted(groups.items()):
    clean=[v for v in vals if v is not None]
    if len(clean)<2: print(f"{w:<16} {len(clean):<6} {str(clean[0] if clean else 'N/A'):<12} {'N/A':<12}")
    else: print(f"{w:<16} {len(clean):<6} {statistics.median(clean):<12.6f} {statistics.stdev(clean):<12.6f}")
print("\nSummary CSV written to: results_frozen_summary.csv")
PYEOF
log "[OK] extraction complete"

# ============================ ARCHIVE =======================================
log "======================================== ARCHIVE"
tar_name="aneris_frozen_evals_$(date +%Y%m%d_%H%M%S).tar.gz"
# Tar failure is FATAL (review WP-4.2b): the previous form swallowed tar
# errors (2>/dev/null || true), printed "Archive: ..." regardless, and the
# console then instructed to send an archive that may not exist.
if ! tar czf "$tar_name" "$LOG_DIR" results_frozen results/experiments/metis-v2_*_frozen.json "$OUT_CSV"; then
  log "!!! FATAL: archive creation failed for $tar_name"
  exit 1
fi
[[ -s "$tar_name" ]] || { log "!!! FATAL: archive $tar_name is empty or missing"; exit 1; }
log "Archive: $tar_name"
log "Send: the tar + $OUT_CSV + this console output."
log "======================================== DONE"
log "Aneris frozen-weights evaluation complete."
