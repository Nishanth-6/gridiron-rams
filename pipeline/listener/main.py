import enum
import io
import logging
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openwakeword.model import Model as WakeWordModel
from silero_vad import get_speech_timestamps, load_silero_vad
from silero_vad.model import OnnxWrapper
import soundfile as sf

from settings import Settings


@dataclass(frozen=True)
class AppState:
    """A AppState dataclass that holds the loaded models and configuration settings."""
    settings: Settings
    ww_model: WakeWordModel
    wakeword_key: str
    vad_model: OnnxWrapper
    http_client: httpx.AsyncClient
    chunk_samples: int

logger = logging.getLogger("listener")


def float_to_int16(audio: np.ndarray) -> np.ndarray:
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)


async def transcribe_command(
    audio: np.ndarray,
    sample_rate: int,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> str:
    """Send audio to the whisper engine server and strip the wake word prefix."""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    buf.seek(0)

    try:
        resp = await http_client.post(
            f"{settings.whisper_url}v1/audio/transcriptions",
            files={"file": ("audio.wav", buf, "audio/wav")},
            data={"model": settings.whisper_model_name, "response_format": "json"},
            timeout=settings.whisper_timeout_s,
        )
        resp.raise_for_status()
    except httpx.HTTPError as e:
        logger.error("Whisper request failed: %s", e)
        return ""

    text = resp.json().get("text", "")
    if not isinstance(text, str):
        raise ValueError(f"Unexpected transcription result type: {type(text)}")
    text = text.strip()

    # Strip wake word from start (case-insensitive)
    # TODO: This is a bit brittle.
    lower = text.lower()
    for prefix in ["hey jarvis,", "hey jarvis", "hey, jarvis,", "hey, jarvis"]:
        if lower.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return text


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()  # type: ignore

    # Configure logging
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logger.info("Loading ML models...")

    # Based on sample rate and chunk_ms, calculate how many samples per chunk we expect to receive from the client
    chunk_samples = int(settings.sample_rate * (settings.chunk_ms / 1000.0))

    # Load openWakeWord model
    ww_model = WakeWordModel()

    # Load Silero VAD model (ONNX)
    # Return type is OnnxWrapper | None, assert it's OnnxWrapper for type checking
    vad_model = load_silero_vad()
    # if not isinstance(vad_model, OnnxWrapper):
    #     raise ValueError(f"Expected ONNX VAD model, got {type(vad_model)}")

    logger.info("All models loaded. Wakeword key: '%s'", settings.wakeword_key)

    # Shared HTTP client for both whisper engine and agent calls
    async with httpx.AsyncClient() as http_client:
        app.state.ctx = AppState(
            settings=settings,
            ww_model=ww_model,
            wakeword_key=settings.wakeword_key,
            vad_model=vad_model,
            http_client=http_client,
            chunk_samples=chunk_samples,
        )

        yield


app = FastAPI(title="Voice Listener", lifespan=lifespan)
# Mount static files for the example frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


class State(enum.Enum):
    """An enum to represent the current state of the listener."""
    LISTENING = "listening"
    CAPTURING = "capturing"
    PROCESSING = "processing"


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.websocket("/ws/audio")
async def audio_ws(websocket: WebSocket):
    """WebSocket endpoint to receive audio chunks, detect wake word, capture command, and return agent response."""
    await websocket.accept()

    # Access the app state and models
    ctx: AppState = app.state.ctx

    pre_roll_chunks = int(ctx.settings.pre_roll_s / (ctx.settings.chunk_ms / 1000.0))
    silence_chunks_needed = int(
        ctx.settings.silence_duration_s / (ctx.settings.chunk_ms / 1000.0)
    ) + 1

    state = State.LISTENING
    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_chunks)
    command_chunks: list[np.ndarray] = []

    logger.info("WebSocket connected, listening for wake word")

    try:
        while True:
            data = await websocket.receive_bytes()
            chunk = np.frombuffer(data, dtype=np.float32).copy()

            # Ensure chunk is the expected size; pad or trim
            if len(chunk) < ctx.chunk_samples:
                chunk = np.pad(chunk, (0, ctx.chunk_samples - len(chunk)))
            elif len(chunk) > ctx.chunk_samples:
                chunk = chunk[:ctx.chunk_samples]

            if state == State.LISTENING:
                pre_roll.append(chunk)
                frame_i16 = float_to_int16(chunk)
                # openWakeWord retuns a dictionary of scores for each wake word key
                # It is untyped, but we know it should be Dict[str, float]

                scores = ctx.ww_model.predict(frame_i16)
                score = float(scores.get(ctx.wakeword_key, 0.0)) # type: ignore

                # If the score is above the threshold, change to capture state
                if score >= ctx.settings.wakeword_threshold:
                    logger.info("Wake word detected (score=%.3f)", score)
                    state = State.CAPTURING
                    command_chunks = list(pre_roll)
                    await websocket.send_json({"event": "wake_word_detected"})

            elif state == State.CAPTURING:
                command_chunks.append(chunk)

                # Run VAD on a trailing window so it has enough
                # context to reliably detect speech.  Only start
                # checking once we've accumulated silence_duration_s
                # worth of audio.
                if len(command_chunks) >= silence_chunks_needed:
                    trailing_audio = np.concatenate(
                        command_chunks[-silence_chunks_needed:]
                    )
                    speech = get_speech_timestamps(
                        torch.from_numpy(trailing_audio),
                        ctx.vad_model,
                        sampling_rate=ctx.settings.sample_rate,
                    )
                    if len(speech) == 0:
                        state = State.PROCESSING

            if state == State.PROCESSING:
                await websocket.send_json({"event": "processing"})
                logger.info("Silence detected, transcribing %d chunks", len(command_chunks))

                audio = np.concatenate(command_chunks)
                command = await transcribe_command(
                    audio, ctx.settings.sample_rate, ctx.settings, ctx.http_client
                )

                if not command:
                    logger.warning("Empty transcription, returning to listening")
                    await websocket.send_json({"event": "empty_transcription"})
                    ctx.ww_model.reset()
                    state = State.LISTENING
                    pre_roll.clear()
                    command_chunks = []
                    continue

                logger.info("Transcribed command: '%s'", command)

                # Send to agent container and get response
                try:
                    resp = await ctx.http_client.post(
                        f"{ctx.settings.agent_url}chat",
                        json={"message": command},
                        timeout=ctx.settings.agent_timeout_s,
                    )
                    resp.raise_for_status()
                    agent_response = resp.json().get("response", "")
                except httpx.HTTPError as e:
                    logger.error("Agent request failed: %s", e)
                    agent_response = f"Error contacting agent: {e}"

                # Send the agent response back to the frontend
                await websocket.send_json({
                    "event": "result",
                    "command": command,
                    "response": agent_response,
                })
                logger.info("Agent response: %s", agent_response)

                # Reset to listening
                ctx.ww_model.reset()
                state = State.LISTENING
                pre_roll.clear()
                command_chunks = []

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception:
        logger.exception("WebSocket error")
