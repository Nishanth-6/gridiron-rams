"""
serve.py — OpenAI-compatible API server for the Gemma TRT engine
─────────────────────────────────────────────────────────────────
Sits in the same directory as test_gemma_trt.py and config.py.

Install deps:
    pip install fastapi uvicorn

Run:
    python serve.py
    python serve.py --host 0.0.0.0 --port 8000

Endpoints:
    GET  /v1/models
    POST /v1/chat/completions
    POST /v1/completions

OpenAI client example:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
    resp = client.chat.completions.create(
        model="gridiron-rams-gemma",
        messages=[{"role": "user", "content": "turn on the living room lights"}]
    )
    print(resp.choices[0].message.content)
"""

import argparse
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional
import tensorrt as trt
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoTokenizer

MODEL_DIR = "/home/engines/GemmaModel/"
ENGINE_PATH = "/home/engines/GemmaEngine/gemma_thor.engine"
MAX_OUTPUT_TOKENS_INFERENCE = 128  # max new tokens during trtexec --testTime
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
    - brightness is 0-100
    - temperature is int >= 0
- GetLiveContext input: {}

Schema:
{"tool_calls":[{"name":"<tool>","input":{...}}]}
"""


MODEL_NAME = "gridiron-rams-gemma"

class GemmaEngine:
    def __init__(self, engine_path: str, tokenizer):
        self.tokenizer = tokenizer
        self.stream = torch.cuda.Stream()

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        # Discover I/O tensors and detect KV cache
        self.n_kv_layers = 0
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if name.startswith("past_key_"):
                self.n_kv_layers += 1

        if self.n_kv_layers > 0:
            kv_shape = self.engine.get_tensor_shape("past_key_0")
            self.num_kv_heads = int(kv_shape[1])
            self.head_dim = int(kv_shape[3])
            logits_shape = self.engine.get_tensor_shape("logits")
            self.vocab_size = int(logits_shape[-1])
            # Dummy buffer — TRT requires non-null address even for 0-length tensors
            self._kv_dummy = torch.zeros(1, dtype=torch.float32, device="cuda")
            print(
                f"✓ KV-cache engine: {self.n_kv_layers} layers, "
                f"kv_heads={self.num_kv_heads}, head_dim={self.head_dim}, "
                f"vocab={self.vocab_size}"
            )
        else:
            self.input_name = self.output_name = None
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.input_name = name
                else:
                    self.output_name = name
            shape = self.engine.get_tensor_shape(self.output_name)
            self.vocab_size = int(shape[-1])
            print(
                f"✓ Legacy engine  input='{self.input_name}'  "
                f"output='{self.output_name}'  vocab={self.vocab_size}"
            )

    def _forward_legacy(self, ids_gpu: torch.Tensor) -> torch.Tensor:
        seq = ids_gpu.shape[1]
        out = torch.empty((1, seq, self.vocab_size), dtype=torch.float32, device="cuda")
        self.context.set_input_shape(self.input_name, (1, seq))
        self.context.set_tensor_address(self.input_name, ids_gpu.data_ptr())
        self.context.set_tensor_address(self.output_name, out.data_ptr())
        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return out

    def _forward_kv(
        self, input_ids: torch.Tensor, past_kv: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seq_len = input_ids.shape[1]
        past_len = past_kv[0].shape[2]
        present_len = past_len + seq_len
        self._stop_seq = self.tokenizer.encode("[\\RESPONSE]", add_special_tokens=False)

        self.context.set_input_shape("input_ids", (1, seq_len))
        self.context.set_tensor_address("input_ids", input_ids.data_ptr())
        # ▼▼▼ ADD THIS BLOCK ▼▼▼
        full_seq_len        = past_len + seq_len
        attention_mask      = torch.ones((1, full_seq_len), dtype=torch.int64, device="cuda")
        self._attn_mask_buf = attention_mask   # keep alive until synchronize()
        self.context.set_input_shape("attention_mask", (1, full_seq_len))
        self.context.set_tensor_address("attention_mask", attention_mask.data_ptr())
        # ▲▲▲ END ADD ▲▲▲
        dummy_addr = self._kv_dummy.data_ptr()
        for i in range(self.n_kv_layers):
            k, v = past_kv[i * 2], past_kv[i * 2 + 1]
            self.context.set_input_shape(f"past_key_{i}", tuple(k.shape))
            self.context.set_input_shape(f"past_value_{i}", tuple(v.shape))
            self.context.set_tensor_address(f"past_key_{i}", k.data_ptr() or dummy_addr)
            self.context.set_tensor_address(
                f"past_value_{i}", v.data_ptr() or dummy_addr
            )

        logits = torch.empty(
            (1, 1, self.vocab_size), dtype=torch.float32, device="cuda"
        )
        self.context.set_tensor_address("logits", logits.data_ptr())

        present_kv = []
        for i in range(self.n_kv_layers):
            pk = torch.empty(
                (1, self.num_kv_heads, present_len, self.head_dim),
                dtype=torch.float32,
                device="cuda",
            )
            pv = torch.empty(
                (1, self.num_kv_heads, present_len, self.head_dim),
                dtype=torch.float32,
                device="cuda",
            )
            self.context.set_tensor_address(f"present_key_{i}", pk.data_ptr())
            self.context.set_tensor_address(f"present_value_{i}", pv.data_ptr())
            present_kv.extend([pk, pv])

        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return logits, present_kv

    def _check_stop(self, generated: list[int]) -> bool:
        n = len(self._stop_seq)
        if len(generated) < n:
            return False
        return generated[-n:] == self._stop_seq

    def generate_timed(
        self, input_ids: torch.Tensor, max_new_tokens: int = MAX_OUTPUT_TOKENS_INFERENCE
    ):
        """
        Returns (output_ids_cpu, ttft_ms, total_ms, n_new_tokens).
        TTFT = time until first new token is produced.
        """
        eos_id = self.tokenizer.eos_token_id
        ttft_ms = None
        t_start = time.perf_counter()

        if self.n_kv_layers == 0:
            # Legacy path
            current = input_ids.to(dtype=torch.int64, device="cuda")
            generated = []
            for step in range(max_new_tokens):
                logits = self._forward_legacy(current)
                next_tok = int(logits[0, -1, :].argmax())
                if step == 0:
                    ttft_ms = (time.perf_counter() - t_start) * 1000
                generated.append(next_tok)
                current = torch.cat(
                    [
                        current,
                        torch.tensor([[next_tok]], dtype=torch.int64, device="cuda"),
                    ],
                    dim=1,
                )
                if next_tok == eos_id or self._check_stop(generated):
                    break
            total_ms = (time.perf_counter() - t_start) * 1000
            n_new = current.shape[1] - input_ids.shape[1]
            return current.cpu(), ttft_ms or total_ms, total_ms, n_new

        # KV cache path
        ids = input_ids.to(dtype=torch.int64, device="cuda")
        past_kv = [
            torch.empty(
                (1, self.num_kv_heads, 0, self.head_dim),
                dtype=torch.float32,
                device="cuda",
            )
            for _ in range(self.n_kv_layers * 2)
        ]

        generated = []
        current_ids = ids
        for step in range(max_new_tokens):
            logits, past_kv = self._forward_kv(current_ids, past_kv)
            next_tok = int(logits[0, -1, :].argmax())
            if step == 0:
                ttft_ms = (time.perf_counter() - t_start) * 1000
            generated.append(next_tok)
            if next_tok == eos_id or self._check_stop(generated):
                break
            current_ids = torch.tensor([[next_tok]], dtype=torch.int64, device="cuda")

        total_ms = (time.perf_counter() - t_start) * 1000
        n_new = len(generated)
        gen_t = torch.tensor([generated], dtype=torch.int64)
        output = torch.cat([input_ids.cpu(), gen_t], dim=1)
        return output, ttft_ms or total_ms, total_ms, n_new


# ── Globals ───────────────────────────────────────────────────────────────────
_engine: Optional[GemmaEngine] = None
_tokenizer = None


# ── Startup / shutdown ────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine, _tokenizer
    print("[serve] Loading tokenizer...")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    print("[serve] Loading TRT engine...")
    _engine = GemmaEngine(ENGINE_PATH, _tokenizer)

    # Warmup — avoids cold-start latency on first real request
    print("[serve] Warming up engine...")
    _d = _tokenizer("warmup", return_tensors="pt")
    _engine.generate_timed(_d["input_ids"], max_new_tokens=8)
    print("[serve] Ready.\n")
    yield


app = FastAPI(title="Gemma TRT Server", lifespan=lifespan)


# ── JSON extraction ───────────────────────────────────────────────────────────
_RESPONSE_RE = re.compile(r"\[RESPONSE\](.*?)\[\\*RESPONSE\]", re.DOTALL)


def extract_json(raw: str) -> dict:
    m = _RESPONSE_RE.search(raw)
    if m:
        raw = m.group(1).strip()
    s, e = raw.find("{"), raw.rfind("}") + 1
    if s == -1 or e == 0:
        return {"error": "no_json", "raw": raw[:80]}
    try:
        return json.loads(raw[s:e])
    except json.JSONDecodeError as ex:
        return {"error": "json_parse_error", "detail": str(ex), "raw": raw[:80]}


# ── Pydantic schemas (OpenAI-compatible) ──────────────────────────────────────
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_NAME
    messages: List[ChatMessage]
    max_tokens: Optional[int] = MAX_OUTPUT_TOKENS_INFERENCE
    temperature: Optional[float] = 0.0  # default greedy — matches test script
    stream: Optional[bool] = False


class CompletionRequest(BaseModel):
    model: str = MODEL_NAME
    prompt: str
    max_tokens: Optional[int] = MAX_OUTPUT_TOKENS_INFERENCE
    temperature: Optional[float] = 0.0
    stream: Optional[bool] = False


# ── Core inference helper ─────────────────────────────────────────────────────
def _infer(user_cmd: str, max_new_tokens: int) -> tuple[str, dict, float]:
    """
    Build the exact same prompt format as test_gemma_trt.py,
    run TRT inference, return (raw_text, parsed_json, latency_ms).
    """
    prompt = (
        f"<start_of_turn>user\n{SYSTEM_PROMPT}\n{user_cmd}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    inputs = _tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = inputs["input_ids"]

    t0 = time.perf_counter()
    output = _engine.generate_timed(input_ids, max_new_tokens=max_new_tokens)[0]
    ms = (time.perf_counter() - t0) * 1000

    new_toks = output[0][input_ids.shape[1] :]
    raw = _tokenizer.decode(new_toks, skip_special_tokens=True).strip()
    parsed = extract_json(raw)
    return raw, parsed, ms


def _usage(prompt: str, completion: str) -> dict:
    p = len(_tokenizer.encode(prompt))
    c = len(_tokenizer.encode(completion))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not loaded")

    # Extract the last user message as the command
    user_msgs = [m for m in req.messages if m.role == "user"]
    if not user_msgs:
        raise HTTPException(status_code=400, detail="No user message found")
    user_cmd = user_msgs[-1].content

    raw, parsed, ms = _infer(user_cmd, req.max_tokens or MAX_OUTPUT_TOKENS_INFERENCE)

    # Return raw text as content AND tool_calls if the model produced them
    tool_calls = None
    if "tool_calls" in parsed:
        tool_calls = [
            {
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc.get("input", {})),
                },
            }
            for tc in parsed["tool_calls"]
        ]

    message = {
        "role": "assistant",
        "content": raw,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "stop",
            }
        ],
        "usage": _usage(user_cmd, raw),
        "x_latency_ms": round(ms, 1),
    }


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not loaded")

    raw, parsed, ms = _infer(req.prompt, req.max_tokens or MAX_OUTPUT_TOKENS_INFERENCE)

    return {
        "id": f"cmpl-{uuid.uuid4().hex[:8]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "text": raw,
                "finish_reason": "stop",
            }
        ],
        "usage": _usage(req.prompt, raw),
        "x_latency_ms": round(ms, 1),
    }


# ── CLI entry-point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument(
        "--workers", type=int, default=1
    )  # keep 1 — GPU is not thread-safe
    args = parser.parse_args()

    uvicorn.run(
        "gemma_engine_serve:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info",
    )
