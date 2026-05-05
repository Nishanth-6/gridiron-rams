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

    # Silence detection.
    #
    # Noise floor: averaged from `warmup_s` of audio after connect, then
    # drifted via EMA (`noise_ema_alpha`) while LISTENING, frozen during
    # CAPTURING.
    #
    # Speech detection in CAPTURING is drop-from-peak:
    #  - Track a decaying peak RMS (`peak_decay_per_chunk`) of speech.
    #  - `speech_seen` flips True once the peak exceeds
    #    `noise_rms * speech_rms_multiplier`.
    #  - A chunk is silence when its RMS falls below
    #    max(noise_rms * speech_rms_multiplier * silence_floor_ratio,
    #        speech_peak * silence_drop_ratio)
    #    — the first term keeps us from declaring silence below ambient,
    #    the second ties the silence threshold to how loud the speaker
    #    actually was, so we work for both quiet and loud voices.
    #  - End-of-speech: `silence_duration_ms` of trailing silence after
    #    `speech_seen` is True. `max_capture_s` is a hard cap.
    warmup_s: float = 1.5
    silence_duration_ms: int = 250
    noise_ema_alpha: float = 0.05
    speech_rms_multiplier: float = 1.8
    silence_drop_ratio: float = 0.4
    silence_floor_ratio: float = 0.7
    peak_decay_per_chunk: float = 0.97
    max_capture_s: float = 15.0

    whisper_url: HttpUrl = HttpUrl("http://engines:8030")
    whisper_timeout_s: float = 30.0
    whisper_model_name: str = "whisper-trt-small"

    log_level: str = "INFO"

    # Periodic INFO log of `state rms noise_rms`. Set to 0 to disable.
    audio_log_interval_s: float = 1.0
