"""
Shared engine configuration for Docker startup, serving, and TRT builds.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _first_existing_path(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _env_is_set(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value != ""


def _resolve_storage_dir(env_name: str, preferred: Path, fallback: Path) -> Path:
    if _env_is_set(env_name):
        return _ensure_dir(_env_path(env_name, preferred))
    if _env_is_set("GRIDIRON_ENGINE_ROOT"):
        return _ensure_dir(preferred)
    return _first_existing_path(preferred, fallback)


_DEFAULT_ENGINE_PYTHON = Path("/home/nbrem/whisper_env/bin/python")
ENGINE_PYTHON = os.environ.get(
    "GRIDIRON_ENGINE_PYTHON",
    str(_DEFAULT_ENGINE_PYTHON if _DEFAULT_ENGINE_PYTHON.exists() else "python3"),
)
ENGINE_ROOT = _env_path("GRIDIRON_ENGINE_ROOT", Path("/home/engines"))
if _env_is_set("GRIDIRON_ENGINE_ROOT"):
    _ensure_dir(ENGINE_ROOT)
_REPO_GEMMA_MODEL_DIR = REPO_ROOT / "Training" / "Gemma_model" / "TensorRt_Engine_Gemma" / "GemmaModel"
_REPO_GEMMA_ENGINE_DIR = REPO_ROOT / "Training" / "Gemma_model" / "TensorRt_Engine_Gemma"
_REPO_WHISPER_ENGINE_ROOT = (
    REPO_ROOT / "Training" / "Whisper_check" / "TensorRt_Engine_Whisper" / "trt_engines"
)

GEMMA_MODEL_REPO = os.environ.get(
    "GRIDIRON_GEMMA_MODEL_REPO",
    "GridRams/gemma-270m-ha-full-ft_new-model_new",
)
GEMMA_MODEL_DIR = _resolve_storage_dir(
    "GRIDIRON_GEMMA_MODEL_DIR",
    ENGINE_ROOT / "GemmaModel",
    _REPO_GEMMA_MODEL_DIR,
)
GEMMA_ENGINE_DIR = _resolve_storage_dir(
    "GRIDIRON_GEMMA_ENGINE_DIR",
    ENGINE_ROOT / "GemmaEngine",
    _REPO_GEMMA_ENGINE_DIR,
)
GEMMA_ENGINE_NAME = os.environ.get("GRIDIRON_GEMMA_ENGINE_NAME", "gemma_thor.engine")
GEMMA_ENGINE_PATH = GEMMA_ENGINE_DIR / GEMMA_ENGINE_NAME
GEMMA_MODEL_NAME = os.environ.get("GRIDIRON_GEMMA_MODEL_NAME", "gridiron-rams-gemma")
GEMMA_MAX_OUTPUT_TOKENS = _env_int("GRIDIRON_GEMMA_MAX_OUTPUT_TOKENS", 128)

GEMMA_SYSTEM_PROMPT = """You are a Home Assistant tool-call generator.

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
    - brightness is 0-100
    - temperature is int >= 0
- GetLiveContext input: {}

Schema:
{"tool_calls":[{"name":"<tool>","input":{...}}]}
"""

WHISPER_MODELS = {
    "tiny": "openai/whisper-tiny",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large-v3": "openai/whisper-large-v3",
}
WHISPER_ENGINE_ROOT = _resolve_storage_dir(
    "GRIDIRON_WHISPER_ENGINE_ROOT",
    ENGINE_ROOT / "WhisperEngine",
    _REPO_WHISPER_ENGINE_ROOT,
)
DEFAULT_WHISPER_ENGINE_NAME = os.environ.get("GRIDIRON_WHISPER_ENGINE", "small")
WHISPER_DEFAULT_LANGUAGE = os.environ.get("GRIDIRON_WHISPER_LANGUAGE", "english")
WHISPER_DEFAULT_TASK = os.environ.get("GRIDIRON_WHISPER_TASK", "transcribe")
WHISPER_MAX_NEW_TOKENS = _env_int("GRIDIRON_WHISPER_MAX_NEW_TOKENS", 256)

SERVER_HOST = os.environ.get("GRIDIRON_SERVER_HOST", "0.0.0.0")
GEMMA_SERVER_PORT = _env_int("GRIDIRON_GEMMA_SERVER_PORT", 8020)
WHISPER_SERVER_PORT = _env_int("GRIDIRON_WHISPER_SERVER_PORT", 8030)

GEMMA_BUILD_DIR = REPO_ROOT / "Training" / "Gemma_model" / "TensorRt_Engine_Gemma"
WHISPER_BUILD_DIR = (
    REPO_ROOT / "Training" / "Whisper_check" / "TensorRt_Engine_Whisper"
)
GEMMA_BUILD_SCRIPT = GEMMA_BUILD_DIR / "build.sh"
WHISPER_BUILD_SCRIPT = WHISPER_BUILD_DIR / "build.sh"


def whisper_engine_dir(engine_name: str | None = None) -> Path:
    return WHISPER_ENGINE_ROOT / (engine_name or DEFAULT_WHISPER_ENGINE_NAME)


def whisper_model_id(engine_name: str | None = None) -> str:
    selected = engine_name or DEFAULT_WHISPER_ENGINE_NAME
    return WHISPER_MODELS.get(selected, f"openai/whisper-{selected}")


def shell_exports() -> dict[str, str]:
    whisper_name = DEFAULT_WHISPER_ENGINE_NAME
    whisper_dir = whisper_engine_dir(whisper_name)
    return {
        "ENGINE_PYTHON": ENGINE_PYTHON,
        "REPO_ROOT": str(REPO_ROOT),
        "GEMMA_BUILD_DIR": str(GEMMA_BUILD_DIR),
        "GEMMA_BUILD_SCRIPT": str(GEMMA_BUILD_SCRIPT),
        "GEMMA_MODEL_DIR": str(GEMMA_MODEL_DIR),
        "GEMMA_ENGINE_DIR": str(GEMMA_ENGINE_DIR),
        "GEMMA_ENGINE_PATH": str(GEMMA_ENGINE_PATH),
        "WHISPER_BUILD_DIR": str(WHISPER_BUILD_DIR),
        "WHISPER_BUILD_SCRIPT": str(WHISPER_BUILD_SCRIPT),
        "WHISPER_ENGINE_ROOT": str(WHISPER_ENGINE_ROOT),
        "WHISPER_ENGINE_NAME": whisper_name,
        "WHISPER_ENGINE_DIR": str(whisper_dir),
        "WHISPER_ENCODER_PATH": str(whisper_dir / "encoder.trt"),
        "WHISPER_DECODER_PATH": str(whisper_dir / "decoder.trt"),
        "WHISPER_MODEL_ID": whisper_model_id(whisper_name),
        "SERVER_HOST": SERVER_HOST,
        "GEMMA_SERVER_PORT": str(GEMMA_SERVER_PORT),
        "WHISPER_SERVER_PORT": str(WHISPER_SERVER_PORT),
    }


def _print_shell() -> None:
    for key, value in shell_exports().items():
        print(f"export {key}={shlex.quote(value)}")


def _print_json() -> None:
    print(json.dumps(shell_exports(), indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Emit shared engine configuration.")
    parser.add_argument("--shell", action="store_true", help="Print shell export lines")
    parser.add_argument("--json", action="store_true", help="Print config as JSON")
    args = parser.parse_args()

    if args.shell:
        _print_shell()
    else:
        _print_json()
