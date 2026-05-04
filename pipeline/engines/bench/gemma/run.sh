#!/usr/bin/env bash
# run.sh — Gemma TRT benchmark wrapper
#
# Usage:
#   ./run.sh                # benchmark, skip if bench_results.json already exists
#   ./run.sh --force        # re-run even if results exist
#   ./run.sh --n 200        # any extra flags pass through to benchmark_gemma.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python3}"

FORCE=false
PASSTHROUGH=()
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=true ;;
        *)       PASSTHROUGH+=("$arg") ;;
    esac
done

RESULTS=bench_results.json
if [ "$FORCE" = false ] && [ -f "$RESULTS" ]; then
    echo "✓ Results already exist: $SCRIPT_DIR/$RESULTS"
    echo "  Use --force to re-run"
    exit 0
fi

echo "========================================"
echo "  Gemma TRT Benchmark"
echo "========================================"
exec $PYTHON benchmark_gemma.py "${PASSTHROUGH[@]}"
