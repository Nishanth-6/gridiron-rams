#!/usr/bin/env bash
# build.sh — Full Whisper TRT pipeline: export ONNX → build engines → test
#
# Usage:
#   ./build.sh                                      # all models, full pipeline
#   ./build.sh --models tiny small                  # specific sizes
#   ./build.sh --models tiny --no-export            # skip ONNX export
#   ./build.sh --models tiny --keep-onnx            # don't delete ONNX after build
#   ./build.sh --models tiny --test                 # build + run sanity checks
#   ./build.sh --models tiny --no-export --test     # skip export, rebuild + test
#   ./build.sh --models tiny --no-trt-test          # test ONNX only, skip TRT checks
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-/home/nbrem/whisper_env/bin/python}"

MODELS_ARG=()
SKIP_EXPORT=false
KEEP_ONNX=false
RUN_TEST=false
NO_TRT_TEST=false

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
        --test)        RUN_TEST=true;     shift ;;
        --no-trt-test) RUN_TEST=true; NO_TRT_TEST=true; shift ;;
        -h|--help)
            echo "Usage: $0 [--models tiny small medium large-v3] [--no-export] [--keep-onnx] [--test] [--no-trt-test]"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Build flag strings for python scripts
MODELS_FLAG=""
if [[ ${#MODELS_ARG[@]} -gt 0 ]]; then
    MODELS_FLAG="--models ${MODELS_ARG[*]}"
fi

MODELS_DISPLAY="${MODELS_ARG[*]:-all}"

echo "========================================================"
echo "  Whisper TRT Pipeline"
echo "  Python : $PYTHON"
echo "  Models : $MODELS_DISPLAY"
echo "========================================================"

# ── Step 1: Export ONNX ───────────────────────────────────────────────────────
if [ "$SKIP_EXPORT" = false ]; then
    echo ""
    echo "[1/2] Exporting Whisper models to ONNX (FP32) ..."
    $PYTHON export_onnx.py $MODELS_FLAG
else
    echo ""
    echo "[1/2] Skipping ONNX export (--no-export)"
fi

# ── Step 2: Build TRT engines ─────────────────────────────────────────────────
echo ""
echo "[2/2] Building TRT engines ..."
if [ "$KEEP_ONNX" = false ]; then
    $PYTHON build_engine.py $MODELS_FLAG --cleanup
else
    $PYTHON build_engine.py $MODELS_FLAG
fi

# ── Optional: sanity-check ONNX + TRT engines ────────────────────────────────
if [ "$RUN_TEST" = true ]; then
    echo ""
    echo "[test] Running sanity checks ..."
    if [ "$NO_TRT_TEST" = true ]; then
        $PYTHON test_whisper.py $MODELS_FLAG --no-trt
    else
        $PYTHON test_whisper.py $MODELS_FLAG
    fi
fi

echo ""
echo "========================================================"
echo "  Pipeline complete!"
echo "  Set USE_TRT=True in whisper_jetson_benchmark.py"
echo "========================================================"