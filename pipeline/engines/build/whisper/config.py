"""Local configuration for the Whisper TRT build pipeline.

Build-time constants live here; runtime/deployment config comes from
``settings`` (loaded from environment).
"""

import os

from settings import WHISPER_MODELS, settings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Models to build ───────────────────────────────────────────────────────────
MODELS = dict(WHISPER_MODELS)

# ── Output directories ────────────────────────────────────────────────────────
ONNX_DIR = os.path.join(SCRIPT_DIR, "onnx")
ENGINE_DIR = str(settings.whisper_engine_root)

# ── Whisper audio constants ───────────────────────────────────────────────────
# Whisper always pads/trims to 30 s → 3000 mel frames. Fully static.
ENCODER_MEL_FRAMES = 3000

# ── Decoder sequence lengths ──────────────────────────────────────────────────
# MAX_DEC_SEQ must cover prefix tokens (lang + task ≈ 4) + max_new_tokens.
# Whisper's hard architectural limit is 448; using that so the engine fits any
# reasonable prefix length.
MIN_DEC_SEQ = 1
OPT_DEC_SEQ = 36   # 4 prefix + ~32 typical output tokens
MAX_DEC_SEQ = 448  # Whisper's hard architectural maximum

# ── trtexec build settings ────────────────────────────────────────────────────
BUILDER_OPT_LEVEL = 4
WORKSPACE_MB = 4096
