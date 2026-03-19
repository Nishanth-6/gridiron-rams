"""
config.py — Central configuration for the Gemma TRT pipeline
─────────────────────────────────────────────────────────────
Edit these values to change model paths, sequence lengths,
and engine build parameters. All other scripts import from here.
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_REPO = "GridRams/gemma-270m-ha-full-ft_new-model"
MODEL_DIR = "/home/nbrem/hf_cache/gridiron-rams-model"

# ── Paths ─────────────────────────────────────────────────────────────────────
ONNX_PATH = os.path.join(SCRIPT_DIR, "gemma_thor.onnx")
ENGINE_PATH = os.path.join(SCRIPT_DIR, "gemma_thor.engine")

# ── Token / sequence limits ───────────────────────────────────────────────────
MAX_INPUT_TOKENS = 384  # maximum input sequence length (trtexec --maxShapes)
OPT_INPUT_TOKENS = 256  # optimal input sequence length (trtexec --optShapes)
MAX_OUTPUT_TOKENS = 128  # max new tokens generated during inference
MAX_OUTPUT_TOKENS_INFERENCE = 128  # max new tokens during trtexec --testTime

# ── TRT engine build settings ─────────────────────────────────────────────────
BUILDER_OPT_LEVEL = 4  # trtexec --builderOptimizationLevel (0-5)
WORKSPACE_MB = 4096  # trtexec --memPoolSize workspace (MB)

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a Home Assistant tool-call generator.

Return ONLY JSON wrapped in:
[RESPONSE]
{ ... }
[\RESPONSE]

If unsupported or ambiguous, return:
[RESPONSE]
{"error":"unsupported_command"}
[\RESPONSE]

Output exactly ONE tool call.

Tools:
- HassTurnOn input: {name?, area?, floor?, domain?, device_class?}
- HassTurnOff input: {name?, area?, floor?, domain?, device_class?}
- HassLightSet input: {name?, area?, floor?, domain?, color?, temperature?, brightness?}
    - brightness is 0–100
    - temperature is int >= 0
- GetLiveContext input: {}

Schema:
{"tool_calls":[{"name":"<tool>","input":{...}}]}
"""
