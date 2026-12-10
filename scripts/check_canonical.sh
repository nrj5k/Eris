#!/bin/bash
# ============================================================================
# check_canonical.sh — one-impl-per-type tripwire for eris-v2.0-rc
#
# One-impl-per-type tripwire (spirit-promotion, 2026-12-10): SPEC.md's
# canonical register is mechanically guarded; duplicates are review findings
# AND CI failures.
#
# Scans the live Rust source under src/ and burnme-rly/src/, excludes
# burn-itransformer/, target/, backup/reject files, and lines that are
# sweep comments (leading // or #), then counts canonical-type definitions.
# Fails if any type appears more often than its registered maximum.
# ============================================================================

set -euo pipefail

# ----------------------------------------------------------------------------
# Args
# ----------------------------------------------------------------------------
VERBOSE=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

One-implementation-per-type tripwire. Verifies that canonical types and
functions declared in docs/SPEC.md do not sprout duplicate live definitions.

Options:
  --verbose      Print the full per-row table even when all checks pass.
  -h, --help     Show this help text.
EOF
    exit 0
}

for arg in "$@"; do
    case "$arg" in
        --verbose) VERBOSE=1 ;;
        -h|--help) usage ;;
        --*)       echo "ERROR: unknown option $arg" >&2; exit 1 ;;
    esac
done

# ----------------------------------------------------------------------------
# Canonical register: pattern | max_allowed | friendly_name
# ----------------------------------------------------------------------------
checks=(
    'pub struct HybridRingBuffer\b|1|HybridRingBuffer'
    'pub struct DiscreteSpace\b|1|DiscreteSpace'
    'pub struct StepResult\b|1|StepResult'
    'pub struct Info\b|1|Info'
    'pub struct TierConfig\b|1|TierConfig'
    'pub trait GpuTrainable\b|1|GpuTrainable'
    'pub fn compute_td_loss\b|2|compute_td_loss'
    'pub struct Transition\b|2|Transition'
)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
# Live-source file enumerator. Restricted to the two production source trees;
# rejects backup/reject artifacts.
source_files() {
    find src burnme-rly/src -type f -name '*.rs' \
        ! -name '*.bak' \
        ! -name '*.rej' \
        -print0
}

# Count live occurrences of a regex pattern, dropping commented sweep lines.
count_live() {
    local pattern="$1"
    source_files | xargs -0 grep -nHE "$pattern" 2>/dev/null \
        | grep -v '^[^:]*:[0-9]*:[[:space:]]*//' \
        | grep -v '^[^:]*:[0-9]*:[[:space:]]*#' \
        | wc -l
}

# Full matching lines (file:line:content) for verbose reporting.
list_live() {
    local pattern="$1"
    source_files | xargs -0 grep -nHE "$pattern" 2>/dev/null \
        | grep -v '^[^:]*:[0-9]*:[[:space:]]*//' \
        | grep -v '^[^:]*:[0-9]*:[[:space:]]*#' \
        || true
}

# ----------------------------------------------------------------------------
# Run checks
# ----------------------------------------------------------------------------
fail=0
rows=()
matches=()

for check in "${checks[@]}"; do
    IFS='|' read -r pattern max name <<< "$check"
    count=$(count_live "$pattern")
    if [[ "$count" -le "$max" ]]; then
        status="PASS"
    else
        status="FAIL"
        fail=1
    fi
    rows+=("$(printf "%-15s %4s  %2d / %d" "$name" "$status" "$count" "$max")")
    matches+=("$(list_live "$pattern")")
done

# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
if [[ $fail -eq 1 ]]; then
    echo "FAIL: canonical one-impl-per-type tripwire detected violations."
    echo ""
    echo "Canonical register check (max allowed):"
    echo "----------------------------------------"
    for i in "${!rows[@]}"; do
        if [[ "${rows[$i]}" == *"  FAIL"* ]]; then
            echo "${rows[$i]}"
            if [[ $VERBOSE -eq 1 ]] || [[ -n "${matches[$i]}" ]]; then
                echo "  matching lines:"
                printf '%s\n' "${matches[$i]}" | sed 's/^/    /'
            fi
        fi
    done
    echo ""
    echo "Resolve duplicates, update docs/SPEC.md if an exemption is needed,"
    echo "and re-run this script locally before pushing."
    exit 1
fi

if [[ $VERBOSE -eq 1 ]]; then
    echo "PASS: canonical one-impl-per-type tripwire."
    echo ""
    echo "Canonical register check (max allowed):"
    echo "----------------------------------------"
    for row in "${rows[@]}"; do
        echo "$row"
    done
else
    echo "PASS: canonical one-impl-per-type tripwire (all ${#rows[@]} checks within limits)."
fi

exit 0
