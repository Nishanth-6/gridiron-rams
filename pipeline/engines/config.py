"""Shared engine configuration loaded from env vars and pipeline/.env."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]

WHISPER_MODELS = {
    "tiny": "openai/whisper-tiny",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large-v3": "openai/whisper-large-v3",
}

GEMMA_BUILD_DIR = REPO_ROOT / "Training" / "Gemma_model" / "TensorRt_Engine_Gemma"
WHISPER_BUILD_DIR = REPO_ROOT / "Training" / "Whisper_check" / "TensorRt_Engine_Whisper"
GEMMA_BUILD_SCRIPT = GEMMA_BUILD_DIR / "build.sh"
WHISPER_BUILD_SCRIPT = WHISPER_BUILD_DIR / "build.sh"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GRIDIRON_",
        env_file=str(REPO_ROOT / "pipeline" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    engine_python: str = "python3"
    engine_root: Path = Path("/home/engines")

    gemma_model_repo: str = "GridRams/gemma-270m-ha-full-ft_new-model_new"
    gemma_model_dir: Optional[Path] = None
    gemma_engine_dir: Optional[Path] = None
    gemma_engine_name: str = "gemma_thor.engine"
    gemma_model_name: str = "gridiron-rams-gemma"
    gemma_max_output_tokens: int = 128

    whisper_engine: str = "small"
    whisper_engine_root: Optional[Path] = None
    whisper_language: str = "english"
    whisper_task: str = "transcribe"
    whisper_max_new_tokens: int = 256

    server_host: str = "0.0.0.0"
    gemma_server_port: int = 8020
    whisper_server_port: int = 8030

    @model_validator(mode="after")
    def _fill_derived_paths(self) -> "Settings":
        if self.gemma_model_dir is None:
            self.gemma_model_dir = self.engine_root / "GemmaModel"
        if self.gemma_engine_dir is None:
            self.gemma_engine_dir = self.engine_root / "GemmaEngine"
        if self.whisper_engine_root is None:
            self.whisper_engine_root = self.engine_root / "WhisperEngine"
        return self

    @property
    def gemma_engine_path(self) -> Path:
        return self.gemma_engine_dir / self.gemma_engine_name

    def whisper_engine_dir(self, engine_name: Optional[str] = None) -> Path:
        return self.whisper_engine_root / (engine_name or self.whisper_engine)

    def whisper_model_id(self, engine_name: Optional[str] = None) -> str:
        selected = engine_name or self.whisper_engine
        return WHISPER_MODELS.get(selected, f"openai/whisper-{selected}")


settings = Settings()
