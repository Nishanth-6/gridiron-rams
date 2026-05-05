#!/usr/bin/env bash
# build.sh — Whisper TRT pipeline: export ONNX → build engines
#
# Usage:
#   ./build.sh                                      # all models
#   ./build.sh --models tiny small                  # specific sizes
#   ./build.sh --models tiny --no-export            # skip ONNX export
#   ./build.sh --models tiny --keep-onnx            # don't delete ONNX after build
#   ./build.sh --models tiny --force                # rebuild even if engines exist
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python3}"

MODELS_ARG=()
SKIP_EXPORT=false
KEEP_ONNX=false
FORCE=false

# ── Argument parsing ──────────────────────────────────────────────────────────
# --models consumes subsequent bare words (no leading --) as model names,
# stopping when it sees another flag or runs out of arguments.
while [[ $# -gt 0 ]]; do
    case "$1" in
        --models)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                MODELS_ARG+=("$1")
                shift
            done
            ;;
        --no-export)   SKIP_EXPORT=true;  shift ;;
        --keep-onnx)   KEEP_ONNX=true;    shift ;;
        --force)       FORCE=true;        shift ;;
        -h|--help)
            echo "Usage: $0 [--models tiny small medium large-v3] [--no-export] [--keep-onnx] [--force]"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

MODELS_FLAG=""
if [[ ${#MODELS_ARG[@]} -gt 0 ]]; then
    MODELS_FLAG="--models ${MODELS_ARG[*]}"
fi

MODELS_DISPLAY="${MODELS_ARG[*]:-all}"

echo "========================================================"
echo "  Whisper TRT Pipeline"
echo "  Python : $PYTHON"
echo "  Models : $MODELS_DISPLAY"
echo "  Force  : $FORCE"
echo "========================================================"

# Resolve which model tags will actually need work, and short-circuit if every
# requested model already has its engines on disk. This saves the multi-minute
# ONNX re-export step that the python-level skip cannot reach.
if [ "$FORCE" = false ]; then
    NEED_BUILD=$($PYTHON - "${MODELS_ARG[@]:-all}" <<'PY'
import sys
from pathlib import Path
from config import MODELS, ENGINE_DIR

requested = sys.argv[1:]
if not requested or requested == ["all"]:
    requested = list(MODELS.keys())

missing = []
for tag in requested:
    edir = Path(ENGINE_DIR) / tag
    if not (edir / "encoder.trt").exists() or not (edir / "decoder.trt").exists():
        missing.append(tag)

print(" ".join(missing))
PY
)

    if [ -z "$NEED_BUILD" ]; then
        echo ""
        echo "✓ All requested Whisper engines already exist — nothing to do"
        echo "  Use --force to rebuild"
        exit 0
    fi
    echo ""
    echo "  Will build : $NEED_BUILD"
fi

EXTRA_FLAGS=""
[ "$FORCE" = true ] && EXTRA_FLAGS="--force"

if [ "$SKIP_EXPORT" = false ]; then
    echo ""
    echo "[1/2] Exporting Whisper models to ONNX (FP32) ..."
    $PYTHON export_onnx.py $MODELS_FLAG $EXTRA_FLAGS
else
    echo ""
    echo "[1/2] Skipping ONNX export (--no-export)"
fi

echo ""
echo "[2/2] Building TRT engines ..."
BUILD_FLAGS=""
[ "$KEEP_ONNX" = false ] && BUILD_FLAGS="$BUILD_FLAGS --cleanup"
[ "$FORCE" = true ]      && BUILD_FLAGS="$BUILD_FLAGS --force"
$PYTHON build_engine.py $MODELS_FLAG $BUILD_FLAGS

echo ""
echo "========================================================"
echo "  Pipeline complete!"
echo "========================================================"
