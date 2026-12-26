#!/bin/bash
# ============================================================================
# check_clippy_baseline.sh — no-new-clippy-warnings enforcer
#
# Enforces the spec's "no NEW warnings" norm without contradicting the
# standing advisory ruling: the absolute clippy warning count stays
# advisory, but any increase over the recorded baseline is blocking.
# (spirit-promotion, 2026-12-10)
# ============================================================================

set -euo pipefail

BASELINE_FILE="scripts/clippy-baseline.txt"
UPDATE=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Compare the current workspace clippy warning count against the recorded
baseline in $BASELINE_FILE. Fails when the current count exceeds the
baseline, enforcing "no new clippy warnings".

Options:
  --update       Rewrite the baseline file with the current warning count.
  -h, --help     Show this help text.
EOF
    exit 0
}

for arg in "$@"; do
    case "$arg" in
        --update)  UPDATE=1 ;;
        -h|--help) usage ;;
        --*)       echo "ERROR: unknown option $arg" >&2; exit 1 ;;
    esac
done

# ----------------------------------------------------------------------------
# Read baseline
# ----------------------------------------------------------------------------
if [[ ! -f "$BASELINE_FILE" ]]; then
    echo "ERROR: baseline file not found: $BASELINE_FILE" >&2
    exit 1
fi

baseline=$(grep -v '^#' "$BASELINE_FILE" | grep -v '^$' | head -n1)
if ! [[ "$baseline" =~ ^[0-9]+$ ]]; then
    echo "ERROR: baseline file $BASELINE_FILE does not contain a valid integer" >&2
    exit 1
fi

# ----------------------------------------------------------------------------
# Measure current warnings
# ----------------------------------------------------------------------------
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT

# Run clippy and capture output so we can both fail-fast on compile errors
# and count warnings with the same semantics as before.
cargo clippy --workspace --all-targets > "$tmp" 2>&1 || true

if grep -q "^error" "$tmp"; then
    echo "ERROR: clippy reported compile errors" >&2
    exit 1
fi

# Round-3 review minor 8: fail fast on ^error (count semantics unchanged — summary lines count deterministically; baseline measured identically).
current=$(grep -c "^warning:" "$tmp" || true)

today=$(date +%Y-%m-%d)

# ----------------------------------------------------------------------------
# --update mode
# ----------------------------------------------------------------------------
if [[ $UPDATE -eq 1 ]]; then
    cat > "$BASELINE_FILE" <<EOF
$current
# update via scripts/check_clippy_baseline.sh --update — last verified: $today
EOF
    echo "Updated baseline: current=$current, baseline=$baseline -> $current (last verified: $today)"
    exit 0
fi

# ----------------------------------------------------------------------------
# Compare
# ----------------------------------------------------------------------------
echo "clippy warning count: current=$current, baseline=$baseline"

if [[ "$current" -gt "$baseline" ]]; then
    echo "FAIL: clippy warning count increased ($current > $baseline)." >&2
    echo "" >&2
    echo "Fix the new warnings. If the increase is intentional and approved," >&2
    echo "update the baseline with:" >&2
    echo "  scripts/check_clippy_baseline.sh --update" >&2
    exit 1
fi

echo "PASS: clippy warning count did not increase."
exit 0
