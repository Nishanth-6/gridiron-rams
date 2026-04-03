#!/usr/bin/env bash
# build.sh — Full pipeline: download model → export ONNX → build TRT engine → test
#
# Usage:
#   ./build.sh              # full pipeline (downloads model, exports ONNX, builds engine, tests)
#   ./build.sh --no-download  # skip model download (if already cached)
#   ./build.sh --keep-onnx    # don't delete ONNX files after engine build
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-/home/nbrem/.venv/bin/python}"

SKIP_DOWNLOAD=false
KEEP_ONNX=false

for arg in "$@"; do
    case "$arg" in
        --no-download) SKIP_DOWNLOAD=true ;;
        --keep-onnx)   KEEP_ONNX=true ;;
        -h|--help)
            echo "Usage: $0 [--no-download] [--keep-onnx]"
            echo "  --no-download  Skip HF model download (use cached)"
            echo "  --keep-onnx    Keep ONNX files after engine build"
            exit 0 ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

echo "========================================"
echo "  Gemma TRT Pipeline"
echo "  Python: $PYTHON"
echo "========================================"

# ── Step 1: Download model ────────────────────────────────────────────────────
if [ "$SKIP_DOWNLOAD" = false ]; then
    echo ""
    echo "[1/4] Downloading model from HuggingFace..."
    $PYTHON get_model.py
else
    echo ""
    echo "[1/4] Skipping model download (--no-download)"
fi

# ── Step 2: Export ONNX ──────────────────────────────────────────────────────
echo ""
echo "[2/4] Exporting model to ONNX..."
$PYTHON export_onnx.py

# ── Step 3: Build TRT engine (+ optional ONNX cleanup) ───────────────────────
echo ""
echo "[3/4] Building TRT engine..."
if [ "$KEEP_ONNX" = false ]; then
    $PYTHON build_engine.py --cleanup
else
    $PYTHON build_engine.py
fi

# ── Step 4: Quick test (non-fatal) ───────────────────────────────────────────
echo ""
echo "[4/4] Running quick test..."
if ! $PYTHON test_gemma_trt.py; then
    echo ""
    echo "⚠ Quick test failed. Engine build completed, but runtime validation did not pass."
    echo "  Try: python benchmark_gemma.py --n 20"
fi

echo ""
echo "========================================"
echo "  Pipeline complete!"
echo "========================================"
