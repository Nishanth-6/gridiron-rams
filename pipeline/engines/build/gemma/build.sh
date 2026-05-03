#!/usr/bin/env bash
# build.sh — Gemma TRT pipeline: download model → export ONNX → build TRT engine
#
# Usage:
#   ./build.sh                 # download, export, build (skips if engine exists)
#   ./build.sh --no-download   # skip HF model download (use cached)
#   ./build.sh --keep-onnx     # keep ONNX files after engine build
#   ./build.sh --force         # rebuild even if engine already exists
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python3}"

SKIP_DOWNLOAD=false
KEEP_ONNX=false
FORCE=false

for arg in "$@"; do
    case "$arg" in
        --no-download) SKIP_DOWNLOAD=true ;;
        --keep-onnx)   KEEP_ONNX=true ;;
        --force)       FORCE=true ;;
        -h|--help)
            echo "Usage: $0 [--no-download] [--keep-onnx] [--force]"
            echo "  --no-download  Skip HF model download (use cached)"
            echo "  --keep-onnx    Keep ONNX files after engine build"
            echo "  --force        Rebuild even if engine already exists"
            exit 0 ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

echo "========================================"
echo "  Gemma TRT Pipeline"
echo "  Python: $PYTHON"
echo "========================================"

# Short-circuit if the engine already exists. The full pipeline
# (download + export + build) takes ~10 minutes, so the early-exit
# here saves the ONNX export step that build_engine.py's own --force
# check cannot reach.
ENGINE_PATH="$($PYTHON -c 'from settings import settings; print(settings.gemma_engine_path)')"
if [ "$FORCE" = false ] && [ -f "$ENGINE_PATH" ]; then
    SIZE_MB=$(( $(stat -c%s "$ENGINE_PATH") / 1024 / 1024 ))
    echo ""
    echo "✓ Engine already exists: $ENGINE_PATH  (${SIZE_MB} MB)"
    echo "  Use --force to rebuild"
    exit 0
fi

if [ "$SKIP_DOWNLOAD" = false ]; then
    echo ""
    echo "[1/3] Downloading model from HuggingFace..."
    $PYTHON get_model.py
else
    echo ""
    echo "[1/3] Skipping model download (--no-download)"
fi

echo ""
echo "[2/3] Exporting model to ONNX..."
$PYTHON export_onnx.py

echo ""
echo "[3/3] Building TRT engine..."
BUILD_FLAGS=()
[ "$KEEP_ONNX" = false ] && BUILD_FLAGS+=("--cleanup")
[ "$FORCE" = true ]      && BUILD_FLAGS+=("--force")
$PYTHON build_engine.py "${BUILD_FLAGS[@]}"

echo ""
echo "========================================"
echo "  Pipeline complete!"
echo "========================================"
