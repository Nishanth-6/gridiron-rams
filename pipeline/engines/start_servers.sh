#!/bin/bash
set -e

echo "[startup] launching Gemma server..."
python /project/gemma_engine_serve.py &

echo "[startup] launching Whisper server..."
python /project/whisper_engine_serve.py &

echo "[startup] both servers running"

# keep container alive
wait