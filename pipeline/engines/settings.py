"""Shared engine configuration.

All values come from environment variables (prefix ``GRIDIRON_``). Inside
Docker the variables are injected by ``docker-compose.yml``. For local
development, point ``GRIDIRON_ENV_FILE`` at a dotenv file to load them.
"""

import os
from pathlib import Path
from typing import Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


WHISPER_MODELS = {
    "tiny": "openai/whisper-tiny",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large-v3": "openai/whisper-large-v3",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GRIDIRON_",
        env_file=os.environ.get("GRIDIRON_ENV_FILE"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    engine_python: str = "python3"
    engine_root: Path = Path("/engines")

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
