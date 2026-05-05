import asyncio
import enum
import io
import logging
import math
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openwakeword.model import Model as WakeWordModel
import soundfile as sf

from settings import Settings


@dataclass(frozen=True)
class AppState:
    """A AppState dataclass that holds the loaded models and configuration settings."""
    settings: Settings
    ww_model: WakeWordModel
    wakeword_key: str
    http_client: httpx.AsyncClient
    chunk_samples: int

logger = logging.getLogger("listener")


def float_to_int16(audio: np.ndarray) -> np.ndarray:
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)


def chunk_rms(chunk: np.ndarray) -> float:
    """Root-mean-square energy of a float32 audio chunk."""
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))


def reset_wakeword(ww_model: WakeWordModel) -> None:
    """Fully reset openWakeWord including its preprocessor audio buffers.

    `ww_model.reset()` alone only clears prediction-score history; the
    preprocessor keeps a rolling raw/mel/feature buffer that retains audio
    from before the call, which causes the just-finished command to
    re-trigger the wake word. Clearing those buffers to their init-time
    state is what actually starts fresh.
    """
    ww_model.reset()
    pre = ww_model.preprocessor
    pre.raw_data_buffer.clear()
    pre.melspectrogram_buffer = np.ones((76, 32))
    pre.feature_buffer = pre._get_embeddings(np.zeros(160000).astype(np.int16))


async def drain_websocket(websocket: WebSocket, timeout: float = 0.02) -> int:
    """Discard any audio chunks already queued on the websocket."""
    drained = 0
    try:
        while True:
            await asyncio.wait_for(websocket.receive_bytes(), timeout=timeout)
            drained += 1
    except asyncio.TimeoutError:
        pass
    return drained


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

    logger.info("All models loaded. Wakeword key: '%s'", settings.wakeword_key)

    # Shared HTTP client for both whisper engine and agent calls
    async with httpx.AsyncClient() as http_client:
        app.state.ctx = AppState(
            settings=settings,
            ww_model=ww_model,
            wakeword_key=settings.wakeword_key,
            http_client=http_client,
            chunk_samples=chunk_samples,
        )

        yield


app = FastAPI(title="Voice Listener", lifespan=lifespan)
# Mount static files for the example frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


class State(enum.Enum):
    """An enum to represent the current state of the listener."""
    WARMUP = "warmup"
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

    chunk_s = ctx.settings.chunk_ms / 1000.0
    pre_roll_chunks = int(ctx.settings.pre_roll_s / chunk_s)
    silence_chunks_needed = math.ceil(ctx.settings.silence_duration_ms / ctx.settings.chunk_ms)
    warmup_chunks_needed = max(1, int(ctx.settings.warmup_s / chunk_s))
    max_capture_chunks = int(ctx.settings.max_capture_s / chunk_s)
    log_interval_chunks = (
        max(1, int(ctx.settings.audio_log_interval_s / chunk_s))
        if ctx.settings.audio_log_interval_s > 0
        else 0
    )
    alpha = ctx.settings.noise_ema_alpha
    speech_mult = ctx.settings.speech_rms_multiplier
    silence_drop = ctx.settings.silence_drop_ratio
    silence_floor = ctx.settings.silence_floor_ratio
    peak_decay = ctx.settings.peak_decay_per_chunk

    state = State.WARMUP
    chunks_since_log = 0
    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_chunks)
    command_chunks: list[np.ndarray] = []

    # Noise floor (rolling RMS of background), seeded from warmup mean,
    # then drifted via EMA while LISTENING. Frozen during CAPTURING.
    noise_rms: float = 0.0
    warmup_rms_sum: float = 0.0
    warmup_chunks_seen: int = 0

    # Per-capture speech tracking.
    speech_seen: bool = False
    silence_run: int = 0

    logger.info("WebSocket connected, warming up for %.2fs", ctx.settings.warmup_s)
    await websocket.send_json({"event": "warming_up"})

    try:
        while True:
            data = await websocket.receive_bytes()
            chunk = np.frombuffer(data, dtype=np.float32).copy()

            # Ensure chunk is the expected size; pad or trim
            if len(chunk) < ctx.chunk_samples:
                chunk = np.pad(chunk, (0, ctx.chunk_samples - len(chunk)))
            elif len(chunk) > ctx.chunk_samples:
                chunk = chunk[:ctx.chunk_samples]

            rms = chunk_rms(chunk)

            if log_interval_chunks:
                chunks_since_log += 1
                if chunks_since_log >= log_interval_chunks:
                    logger.info(
                        "audio %s rms=%.5f noise_rms=%.5f",
                        state.value, rms, noise_rms,
                    )
                    chunks_since_log = 0

            if state == State.WARMUP:
                warmup_rms_sum += rms
                warmup_chunks_seen += 1
                if warmup_chunks_seen >= warmup_chunks_needed:
                    measured = warmup_rms_sum / warmup_chunks_seen
                    # If warmup caught the mic before it actually started
                    # streaming, the floor reads as ~0. Fall back to a
                    # reasonable typical-room value and let the EMA refine.
                    MIN_NOISE_FLOOR = 0.005
                    if measured < MIN_NOISE_FLOOR:
                        logger.warning(
                            "Warmup noise_rms=%.5f looks like silent mic; seeding to %.5f",
                            measured, MIN_NOISE_FLOOR,
                        )
                        noise_rms = MIN_NOISE_FLOOR
                    else:
                        noise_rms = measured
                    state = State.LISTENING
                    logger.info("Warmup complete, noise_rms=%.5f, listening for wake word", noise_rms)
                    await websocket.send_json({"event": "listening"})

            elif state == State.LISTENING:
                # Drift the noise floor while no wake word, this is by
                # definition ambient (the user isn't talking to us yet).
                noise_rms = alpha * rms + (1.0 - alpha) * noise_rms

                pre_roll.append(chunk)
                frame_i16 = float_to_int16(chunk)
                # openWakeWord retuns a dictionary of scores for each wake word key
                # It is untyped, but we know it should be Dict[str, float]

                scores = ctx.ww_model.predict(frame_i16)
                score = float(scores.get(ctx.wakeword_key, 0.0)) # type: ignore

                # If the score is above the threshold, change to capture state
                if score >= ctx.settings.wakeword_threshold:
                    logger.info(
                        "Wake word detected (score=%.3f, noise_rms=%.5f, threshold=%.5f)",
                        score, noise_rms, noise_rms * speech_mult,
                    )
                    state = State.CAPTURING
                    command_chunks = list(pre_roll)
                    speech_seen = False
                    silence_run = 0
                    speech_peak = 0.0
                    capture_rms_min = float("inf")
                    capture_rms_max = 0.0
                    await websocket.send_json({"event": "wake_word_detected"})

            elif state == State.CAPTURING:
                command_chunks.append(chunk)

                # Decaying peak RMS. Adapts down between utterances so we
                # don't latch onto a single loud burst forever.
                speech_peak = max(rms, speech_peak * peak_decay)

                # Speech entry: peak must exceed ambient by `speech_mult`.
                # Once True, stays True for the rest of this capture.
                speech_entry_threshold = noise_rms * speech_mult
                if not speech_seen and speech_peak > speech_entry_threshold:
                    speech_seen = True

                # Silence threshold: low enough to clear a quiet voice, but
                # never below ambient. Drop-from-peak handles loud voices;
                # floor term protects against quiet ones.
                silence_threshold = max(
                    noise_rms * speech_mult * silence_floor,
                    speech_peak * silence_drop,
                )
                is_silence = rms < silence_threshold
                if is_silence:
                    silence_run += 1
                else:
                    silence_run = 0

                capture_rms_min = min(capture_rms_min, rms)
                capture_rms_max = max(capture_rms_max, rms)
                logger.debug(
                    "capture chunk %d: rms=%.5f peak=%.5f sil_th=%.5f silence=%s seen=%s run=%d",
                    len(command_chunks), rms, speech_peak, silence_threshold,
                    is_silence, speech_seen, silence_run,
                )

                # End on trailing silence following at least one speech chunk.
                if speech_seen and silence_run >= silence_chunks_needed:
                    state = State.PROCESSING
                # Hard cap so a noisy room can't capture forever.
                elif len(command_chunks) >= max_capture_chunks:
                    logger.warning(
                        "Max capture length reached (%d chunks); rms min=%.5f max=%.5f peak=%.5f entry=%.5f speech_seen=%s",
                        len(command_chunks), capture_rms_min, capture_rms_max,
                        speech_peak, speech_entry_threshold, speech_seen,
                    )
                    state = State.PROCESSING

            if state == State.PROCESSING:
                await websocket.send_json({"event": "processing"})
                logger.info("Silence detected, transcribing %d chunks", len(command_chunks))

                audio = np.concatenate(command_chunks)
                pipeline_start = time.perf_counter()
                command = await transcribe_command(
                    audio, ctx.settings.sample_rate, ctx.settings, ctx.http_client
                )

                if not command:
                    logger.warning("Empty transcription, returning to listening")
                    await websocket.send_json({"event": "empty_transcription"})
                    drained = await drain_websocket(websocket)
                    if drained:
                        logger.info("Drained %d stale chunks before resuming", drained)
                    reset_wakeword(ctx.ww_model)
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

                pipeline_elapsed = time.perf_counter() - pipeline_start
                logger.info("Pipeline end-to-end (whisper -> agent): %.3fs", pipeline_elapsed)

                # Send the agent response back to the frontend
                await websocket.send_json({
                    "event": "result",
                    "command": command,
                    "response": agent_response,
                })
                logger.info("Agent response: %s", agent_response)

                # Reset to listening. Drain stale audio first so the spoken
                # command can't re-trigger the wake word.
                drained = await drain_websocket(websocket)
                if drained:
                    logger.info("Drained %d stale chunks before resuming", drained)
                reset_wakeword(ctx.ww_model)
                state = State.LISTENING
                pre_roll.clear()
                command_chunks = []

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception:
        logger.exception("WebSocket error")
