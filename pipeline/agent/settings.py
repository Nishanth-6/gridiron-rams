from pathlib import Path

from pydantic import HttpUrl
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "", "env_file": ".env"}

    ha_url: HttpUrl = HttpUrl("http://localhost:8123")
    ha_token: str

    model_name: str = "openai:llama3.1"
    model_base_url: HttpUrl | None = None
    model_api_key: str | None = None

    capture_file: Path = Path("captures/captures.jsonl")
