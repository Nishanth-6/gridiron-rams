#!/usr/bin/env bash
# run.sh — Whisper TRT benchmark wrapper
#
# Usage:
#   ./run.sh                              # benchmark all sizes in settings
#   ./run.sh --models tiny small          # specific sizes
#   ./run.sh --force                      # re-run even if results exist
#   ./run.sh --n 200 --no-hf              # extra flags pass through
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

RESULTS=whisper_results.json
if [ "$FORCE" = false ] && [ -f "$RESULTS" ]; then
    echo "✓ Results already exist: $SCRIPT_DIR/$RESULTS"
    echo "  Use --force to re-run"
    exit 0
fi

echo "========================================================"
echo "  Whisper TRT Benchmark"
echo "========================================================"
exec $PYTHON benchmark_whisper.py "${PASSTHROUGH[@]}"
