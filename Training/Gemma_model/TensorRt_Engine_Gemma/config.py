"""
config.py — Central configuration for the Gemma TRT pipeline
─────────────────────────────────────────────────────────────
Edit these values to change model paths, sequence lengths,
and engine build parameters. All other scripts import from here.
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

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_REPO = SHARED_CONFIG.GEMMA_MODEL_REPO
MODEL_DIR = str(SHARED_CONFIG.GEMMA_MODEL_DIR)

# ── Paths ─────────────────────────────────────────────────────────────────────
ONNX_PATH = os.path.join(SCRIPT_DIR, "gemma_thor.onnx")
ENGINE_PATH = str(SHARED_CONFIG.GEMMA_ENGINE_PATH)

# ── Token / sequence limits ───────────────────────────────────────────────────
MAX_INPUT_TOKENS = 384  # maximum input sequence length (trtexec --maxShapes)
OPT_INPUT_TOKENS = 256  # optimal input sequence length (trtexec --optShapes)
MAX_OUTPUT_TOKENS = SHARED_CONFIG.GEMMA_MAX_OUTPUT_TOKENS  # max new tokens generated during inference
MAX_OUTPUT_TOKENS_INFERENCE = SHARED_CONFIG.GEMMA_MAX_OUTPUT_TOKENS  # max new tokens during trtexec --testTime

# ── TRT engine build settings ─────────────────────────────────────────────────
BUILDER_OPT_LEVEL = 4  # trtexec --builderOptimizationLevel (0-5)
WORKSPACE_MB = 4096  # trtexec --memPoolSize workspace (MB)

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = SHARED_CONFIG.GEMMA_SYSTEM_PROMPT
