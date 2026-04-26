"""
whisper_engine_serve.py
=======================
OpenAI-compatible API server for Whisper TensorRT engines.

Run examples:
    python whisper_engine_serve.py --engine tiny
    python whisper_engine_serve.py --engine large-v3 --port 8021
    python whisper_engine_serve.py --list-engines

Dependencies:
    pip install fastapi uvicorn soundfile transformers
"""

import argparse
import io
import importlib.util
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from transformers import GenerationConfig, WhisperProcessor


def _load_shared_config():
    shared_path = (
        Path(__file__).resolve().parents[1] / "pipeline" / "engines" / "config.py"
    )
    spec = importlib.util.spec_from_file_location("shared_engine_config", shared_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SHARED_CONFIG = _load_shared_config()

ENGINE_ROOT_DEFAULT = str(SHARED_CONFIG.WHISPER_ENGINE_ROOT)
DEFAULT_ENGINE = SHARED_CONFIG.DEFAULT_WHISPER_ENGINE_NAME
MODEL_MAP = dict(SHARED_CONFIG.WHISPER_MODELS)


@dataclass
class RuntimeConfig:
    engine_root: str = ENGINE_ROOT_DEFAULT
    engine: str = DEFAULT_ENGINE
    language: str = SHARED_CONFIG.WHISPER_DEFAULT_LANGUAGE
    task: str = SHARED_CONFIG.WHISPER_DEFAULT_TASK
    max_new_tokens: int = SHARED_CONFIG.WHISPER_MAX_NEW_TOKENS
    model_id: Optional[str] = None

    @property
    def engine_dir(self) -> Path:
        return Path(self.engine_root) / self.engine

    @property
    def hf_model_id(self) -> str:
        if self.model_id:
            return self.model_id
        return MODEL_MAP.get(self.engine, f"openai/whisper-{self.engine}")

    @property
    def served_model_name(self) -> str:
        return f"whisper-trt-{self.engine}"


def _trt_to_torch_dtype(trt_dtype):
    import tensorrt as trt

    mapping = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT64: torch.int64,
        trt.DataType.BOOL: torch.bool,
    }
    return mapping.get(trt_dtype, torch.float32)


class _TRTEngine:
    """Wraps one TRT engine and runs one-shot inference."""

    def __init__(self, engine_path: Path, trt, runtime):
        if not engine_path.exists():
            raise FileNotFoundError(f"Missing TensorRT engine file: {engine_path}")

        print(f"[serve] Loading {engine_path} ...")
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        self.outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.OUTPUT:
                self.outputs[name] = i

    def infer(self, feed: dict) -> dict:
        # Keep tensors alive for TRT execution lifetime.
        bound_inputs = {}

        for name, tensor in feed.items():
            dtype = _trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
            t = tensor.to(device="cuda", dtype=dtype)
            self.context.set_input_shape(name, list(t.shape))
            self.context.set_tensor_address(name, t.data_ptr())
            bound_inputs[name] = t

        results = {}
        for name in self.outputs:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = _trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
            out = torch.empty(shape, dtype=dtype, device="cuda")
            self.context.set_tensor_address(name, out.data_ptr())
            results[name] = out

        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return results


class WhisperTRT:
    def __init__(
        self,
        engine_dir: Path,
        processor: WhisperProcessor,
        device: torch.device,
        max_new_tokens: int = 256,
        language: str = "english",
        task: str = "transcribe",
    ):
        import tensorrt as trt

        self.processor = processor
        self.device = device
        self.max_new_tokens = max_new_tokens

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        self._enc = _TRTEngine(engine_dir / "encoder.trt", trt, runtime)
        self._dec = _TRTEngine(engine_dir / "decoder.trt", trt, runtime)

        gen_cfg = GenerationConfig.from_pretrained(processor.tokenizer.name_or_path)
        forced = processor.get_decoder_prompt_ids(language=language, task=task)
        decoder_start_id = gen_cfg.decoder_start_token_id

        self._prefix = [decoder_start_id] + [tok for _, tok in forced]
        self._eos = processor.tokenizer.eos_token_id
        self._suppress_tokens = list(gen_cfg.suppress_tokens or [])
        self._begin_suppress_tokens = list(gen_cfg.begin_suppress_tokens or [])
        self._no_ts_id = gen_cfg.no_timestamps_token_id

        print(f"[serve] Whisper TRT ready. prefix={self._prefix}")

    def transcribe(self, audio_array: np.ndarray, sampling_rate: int) -> Tuple[str, float, int]:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        feats = self.processor(
            audio_array,
            sampling_rate=sampling_rate,
            return_tensors="pt",
        ).input_features.to(torch.float32)

        enc_out = self._enc.infer({"input_features": feats})
        enc_hidden = enc_out["encoder_hidden_states"]

        generated = list(self._prefix)
        n_tokens = 0

        for _ in range(self.max_new_tokens):
            input_ids = torch.tensor([generated], dtype=torch.int64)
            dec_out = self._dec.infer(
                {
                    "input_ids": input_ids,
                    "encoder_hidden_states": enc_hidden,
                }
            )

            next_logits = dec_out["logits"][0, -1]
            if self._suppress_tokens:
                next_logits[self._suppress_tokens] = float("-inf")
            if n_tokens == 0 and self._begin_suppress_tokens:
                next_logits[self._begin_suppress_tokens] = float("-inf")
            if self._no_ts_id is not None:
                next_logits[self._no_ts_id :] = float("-inf")

            next_token = int(next_logits.argmax())
            generated.append(next_token)
            n_tokens += 1

            if next_token == self._eos:
                break

        torch.cuda.synchronize(self.device)
        latency_s = time.perf_counter() - t0

        new_ids = generated[len(self._prefix) :]
        text = self.processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return text, latency_s, n_tokens


_runtime_cfg = RuntimeConfig()
_runner: Optional[WhisperTRT] = None
_processor: Optional[WhisperProcessor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _runner, _processor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Whisper TRT server requires a CUDA device.")

    print(f"[serve] Engine root: {_runtime_cfg.engine_root}")
    print(f"[serve] Engine name: {_runtime_cfg.engine}")
    print(f"[serve] Engine dir : {_runtime_cfg.engine_dir}")
    print(f"[serve] HF model   : {_runtime_cfg.hf_model_id}")

    if not _runtime_cfg.engine_dir.exists():
        raise RuntimeError(f"Engine directory does not exist: {_runtime_cfg.engine_dir}")

    _processor = WhisperProcessor.from_pretrained(_runtime_cfg.hf_model_id)
    _runner = WhisperTRT(
        engine_dir=_runtime_cfg.engine_dir,
        processor=_processor,
        device=torch.device("cuda"),
        max_new_tokens=_runtime_cfg.max_new_tokens,
        language=_runtime_cfg.language,
        task=_runtime_cfg.task,
    )

    # Warmup run keeps first real request fast.
    warmup_audio = np.zeros(16000, dtype=np.float32)
    _runner.transcribe(warmup_audio, 16000)

    print("[serve] Ready.")
    yield


app = FastAPI(title="Whisper TRT Server", lifespan=lifespan)


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": _runtime_cfg.served_model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/audio/transcriptions")
async def audio_transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default=""),
    response_format: str = Form(default="json"),
):
    if _runner is None:
        raise HTTPException(status_code=503, detail="Engine not loaded")

    if model and model != _runtime_cfg.served_model_name:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' is not served here. Use '{_runtime_cfg.served_model_name}'.",
        )

    if response_format not in {"json", "text"}:
        raise HTTPException(status_code=400, detail="response_format must be 'json' or 'text'")

    try:
        payload = await file.read()
        audio_array, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)
    except Exception as ex:
        raise HTTPException(status_code=400, detail=f"Invalid audio file: {ex}") from ex

    text, latency_s, n_tokens = _runner.transcribe(audio_array, int(sr))

    if response_format == "text":
        return text

    return {
        "text": text,
        "model": _runtime_cfg.served_model_name,
        "x_latency_ms": round(latency_s * 1000.0, 1),
        "x_output_tokens": n_tokens,
    }


@app.get("/health")
async def health():
    return {
        "status": "ok" if _runner is not None else "loading",
        "engine": _runtime_cfg.engine,
        "engine_dir": str(_runtime_cfg.engine_dir),
        "model": _runtime_cfg.served_model_name,
    }


def _available_engines(engine_root: str) -> list:
    root = Path(engine_root)
    if not root.exists():
        return []

    out = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if (p / "encoder.trt").exists() and (p / "decoder.trt").exists():
            out.append(p.name)
    return out


def _resolve_engine_name(engine_arg: str, engine_root: str) -> str:
    p = Path(engine_arg)
    if p.is_absolute():
        return p.name

    if os.path.sep in engine_arg:
        return Path(engine_arg).name

    if Path(engine_root, engine_arg).exists():
        return engine_arg

    return engine_arg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve Whisper TensorRT engine via OpenAI-compatible API")
    parser.add_argument("--host", default=SHARED_CONFIG.SERVER_HOST)
    parser.add_argument("--port", type=int, default=SHARED_CONFIG.WHISPER_SERVER_PORT)
    parser.add_argument("--workers", type=int, default=1)

    parser.add_argument("--engine-root", default=ENGINE_ROOT_DEFAULT)
    parser.add_argument("--engine", default=DEFAULT_ENGINE, help="Engine name under engine-root (e.g. tiny, small, medium, large-v3)")
    parser.add_argument("--model-id", default=None, help="Optional HF model ID override")
    parser.add_argument("--language", default=SHARED_CONFIG.WHISPER_DEFAULT_LANGUAGE)
    parser.add_argument("--task", default=SHARED_CONFIG.WHISPER_DEFAULT_TASK, choices=["transcribe", "translate"])
    parser.add_argument("--max-new-tokens", type=int, default=SHARED_CONFIG.WHISPER_MAX_NEW_TOKENS)
    parser.add_argument("--list-engines", action="store_true")

    args = parser.parse_args()

    engines = _available_engines(args.engine_root)
    if args.list_engines:
        if engines:
            print("Available engines:")
            for e in engines:
                print(f"  - {e}")
        else:
            print(f"No valid engines found in {args.engine_root}")
        raise SystemExit(0)

    resolved_engine = _resolve_engine_name(args.engine, args.engine_root)
    selected_dir = Path(args.engine_root) / resolved_engine

    if not selected_dir.exists():
        raise SystemExit(
            f"Engine directory not found: {selected_dir}\n"
            f"Hint: run with --list-engines to view valid choices."
        )

    _runtime_cfg = RuntimeConfig(
        engine_root=args.engine_root,
        engine=resolved_engine,
        language=args.language,
        task=args.task,
        max_new_tokens=args.max_new_tokens,
        model_id=args.model_id,
    )

    print(
        f"[serve] Starting Whisper server on {args.host}:{args.port} "
        f"with engine '{_runtime_cfg.engine}'"
    )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info",
    )
