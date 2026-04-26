from pydantic import HttpUrl
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "LISTENER_", "env_file": ".env"}

    agent_url: HttpUrl = HttpUrl("http://agent:8000")
    agent_timeout_s: float = 30.0

    wakeword_key: str = "hey_jarvis"
    wakeword_threshold: float = 0.5

    sample_rate: int = 16000
    chunk_ms: int = 80
    pre_roll_s: float = 0.8
    silence_duration_s: float = 2.0

    whisper_url: HttpUrl = HttpUrl("http://engines:8030")
    whisper_timeout_s: float = 30.0
    whisper_model_name: str = "whisper-trt-small"

    log_level: str = "INFO"
