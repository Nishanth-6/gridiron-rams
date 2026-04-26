"""
config.py — Central configuration for the Whisper TRT pipeline
───────────────────────────────────────────────────────────────
Edit this file to change model, paths, and engine parameters.
All other scripts import from here.
"""

import importlib.util
import os
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_shared_config():
    shared_path = (
        Path(__file__).resolve().parents[3] / "pipeline" / "engines" / "config.py"
    )
    spec = importlib.util.spec_from_file_location("shared_engine_config", shared_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SHARED_CONFIG = _load_shared_config()

# ── Models to build ───────────────────────────────────────────────────────────
MODELS = dict(SHARED_CONFIG.WHISPER_MODELS)

# ── Output directories ────────────────────────────────────────────────────────
ONNX_DIR = os.path.join(SCRIPT_DIR, "onnx")
ENGINE_DIR = str(SHARED_CONFIG.WHISPER_ENGINE_ROOT)

# ── Whisper audio constants ───────────────────────────────────────────────────
# Whisper always pads/trims to 30 s → 3000 mel frames. Fully static.
ENCODER_MEL_FRAMES = 3000

# ── Decoder sequence lengths ──────────────────────────────────────────────────
# IMPORTANT: MAX_DEC_SEQ must cover the FULL sequence fed to the decoder:
#   prefix tokens (language + task = typically 4) + max_new_tokens (256)
#   = 260 minimum. Whisper's hard architectural limit is 448.
#   Using 448 here so the engine is never too small regardless of prefix length.
#
# Previous value of 256 caused TRT shape errors at step 253+ because the
# total input_ids length (prefix + generated) exceeded the engine's maxShapes.
MIN_DEC_SEQ = 1
OPT_DEC_SEQ = 36  # 4 prefix + ~32 typical output tokens
MAX_DEC_SEQ = 448  # Whisper's hard architectural maximum

# ── trtexec build settings ────────────────────────────────────────────────────
BUILDER_OPT_LEVEL = 4
WORKSPACE_MB = 4096
PYTHON = "/home/nbrem/whisper_env/bin/activate"
