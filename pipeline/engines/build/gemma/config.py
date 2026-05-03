"""Local configuration for the Gemma TRT build pipeline.

Build-time constants live here; runtime/deployment config comes from
``settings`` (loaded from environment) and the shared ``prompts`` module.
"""

import os

from prompts import GEMMA_SYSTEM_PROMPT
from settings import settings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_REPO = settings.gemma_model_repo
MODEL_DIR = str(settings.gemma_model_dir)

# ── Paths ─────────────────────────────────────────────────────────────────────
ONNX_PATH = os.path.join(SCRIPT_DIR, "gemma_thor.onnx")
ENGINE_PATH = str(settings.gemma_engine_path)

# ── Token / sequence limits ───────────────────────────────────────────────────
MAX_INPUT_TOKENS = 384
OPT_INPUT_TOKENS = 256
MAX_OUTPUT_TOKENS = settings.gemma_max_output_tokens
MAX_OUTPUT_TOKENS_INFERENCE = settings.gemma_max_output_tokens

# ── TRT engine build settings ─────────────────────────────────────────────────
BUILDER_OPT_LEVEL = 4
WORKSPACE_MB = 4096

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = GEMMA_SYSTEM_PROMPT
