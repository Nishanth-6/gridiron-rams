#!/usr/bin/env bash
set -euo pipefail

LAUNCHER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_APP_DIR="${GRIDIRON_ENGINE_APP_DIR:-$LAUNCHER_DIR}"

if [[ ! -f "$ENGINE_APP_DIR/config.py" ]]; then
    ENGINE_APP_DIR="/project/pipeline/engines"
fi

if [[ ! -f "$ENGINE_APP_DIR/config.py" ]]; then
    echo "[startup] ERROR: unable to find engine app directory." >&2
    echo "[startup] Checked: $LAUNCHER_DIR and /project/pipeline/engines" >&2
    exit 1
fi

eval "$("${ENGINE_CONFIG_PYTHON:-python3}" "$ENGINE_APP_DIR/config.py" --shell)"

check_gemma_ready() {
    [[ -d "$GEMMA_MODEL_DIR" && -f "$GEMMA_ENGINE_PATH" ]]
}

check_whisper_ready() {
    [[ -f "$WHISPER_ENCODER_PATH" && -f "$WHISPER_DECODER_PATH" ]]
}

ensure_gemma_ready() {
    if check_gemma_ready; then
        echo "[startup] Gemma artifacts found at $GEMMA_ENGINE_PATH"
        return
    fi

    echo "[startup] Gemma artifacts missing. Running build: $GEMMA_BUILD_SCRIPT"
    (
        cd "$GEMMA_BUILD_DIR"
        PYTHON="$ENGINE_PYTHON" bash "$GEMMA_BUILD_SCRIPT"
    )

    if ! check_gemma_ready; then
        echo "[startup] ERROR: Gemma artifacts are still missing after build." >&2
        echo "[startup] Expected model dir: $GEMMA_MODEL_DIR" >&2
        echo "[startup] Expected engine   : $GEMMA_ENGINE_PATH" >&2
        exit 1
    fi
}

ensure_whisper_ready() {
    if check_whisper_ready; then
        echo "[startup] Whisper artifacts found for '$WHISPER_ENGINE_NAME' at $WHISPER_ENGINE_DIR"
        return
    fi

    echo "[startup] Whisper artifacts missing for '$WHISPER_ENGINE_NAME'. Running build: $WHISPER_BUILD_SCRIPT"
    (
        cd "$WHISPER_BUILD_DIR"
        PYTHON="$ENGINE_PYTHON" bash "$WHISPER_BUILD_SCRIPT" --models "$WHISPER_ENGINE_NAME"
    )

    if ! check_whisper_ready; then
        echo "[startup] ERROR: Whisper artifacts are still missing after build." >&2
        echo "[startup] Expected encoder: $WHISPER_ENCODER_PATH" >&2
        echo "[startup] Expected decoder: $WHISPER_DECODER_PATH" >&2
        exit 1
    fi
}

ensure_gemma_ready
ensure_whisper_ready

echo "[startup] launching Gemma server..."
"$ENGINE_PYTHON" "$ENGINE_APP_DIR/gemma_engine_serve.py" \
    --host "$SERVER_HOST" \
    --port "$GEMMA_SERVER_PORT" &

echo "[startup] launching Whisper server..."
"$ENGINE_PYTHON" "$ENGINE_APP_DIR/whisper_engine_serve.py" \
    --host "$SERVER_HOST" \
    --port "$WHISPER_SERVER_PORT" \
    --engine-root "$WHISPER_ENGINE_ROOT" \
    --engine "$WHISPER_ENGINE_NAME" \
    --model-id "$WHISPER_MODEL_ID" &

echo "[startup] both servers running"
wait
