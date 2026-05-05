#!/usr/bin/env python3
"""
bench_gemma_trt.py — Benchmark fine-tuned Gemma TRT engine on the val split
─────────────────────────────────────────────────────────────────────────────
Metrics (matching whisper benchmark table style):
  Timing  : TTFT, Total infer, Tokens/s, Input tokens/s
  Energy  : Energy/sample J, Avg board power W, Joules/token  (via jtop / tegrastats)
  Memory  : GPU peak MB (mean, max)
  Accuracy: Exact-JSON match, Tool accuracy, JSON validity,
            FuzzyWuzzy ratio/partial, Levenshtein (norm), BLEU

Validation set: last 15% of dataset_final_final.jsonl (same split as GemmaTuning.py)

Usage:
    python bench_gemma_trt.py                               # default engine + full val set
    python bench_gemma_trt.py --engine path/to/engine       # custom engine
    python bench_gemma_trt.py --n 200                       # cap at 200 samples
    python bench_gemma_trt.py --no-energy                   # skip power measurement
    python bench_gemma_trt.py --engines e1.trt e2.trt       # compare multiple engines
"""

import os, re, json, time, threading, argparse, random, subprocess
import numpy as np
import torch
import tensorrt as trt
from dataclasses import dataclass, field
from typing import Optional
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from transformers.generation.streamers import BaseStreamer

# ── Try optional accuracy deps ────────────────────────────────────────────────
try:
    from fuzzywuzzy import fuzz

    HAS_FUZZ = True
except ImportError:
    HAS_FUZZ = False
    print("⚠  fuzzywuzzy not found — pip install fuzzywuzzy python-Levenshtein")

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    HAS_BLEU = True
except ImportError:
    HAS_BLEU = False
    print("⚠  nltk not found — pip install nltk")

try:
    import Levenshtein as lev

    HAS_LEV = True
except ImportError:
    try:
        from rapidfuzz.distance import Levenshtein as lev  # type: ignore

        HAS_LEV = True
    except ImportError:
        HAS_LEV = False
        print("⚠  python-Levenshtein / rapidfuzz not found")

# ── Config (must match GemmaTuning.py) ───────────────────────────────────────
try:
    from config import (
        ENGINE_PATH,
        MODEL_DIR,
        MODEL_REPO,
        MAX_OUTPUT_TOKENS_INFERENCE,
        SYSTEM_PROMPT,
    )
except ImportError:
    ENGINE_PATH = "gemma_thor-engine"
    MODEL_DIR = "output_model"
    MODEL_REPO = "GridRams/gemma-270m-ha-full-ft_new-model_new"
    MAX_OUTPUT_TOKENS_INFERENCE = 64
    SYSTEM_PROMPT = """Convert the user command into Home Assistant JSON.
Wrap output in [RESPONSE]...[\\RESPONSE]. Use {"error": "unsupported_command"} if unsupported.
"""

DATASET_FILE = "dataset_stream_new_model.jsonl"
DATASET_REPO = "GridRams/Synthetic_Dataset"
TRAIN_RATIO = 0.85  # must match GemmaTuning.py
_MY_PID = os.getpid()
from transformers import StoppingCriteria, StoppingCriteriaList

class MultiTokenStopCriteria(StoppingCriteria):
    def __init__(self, stop_sequence: list[int], prompt_len: int):
        self.stop_seq = torch.tensor(stop_sequence, dtype=torch.long)
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs) -> bool:
        generated = input_ids[0, self.prompt_len:]  # only look at new tokens
        if len(generated) < len(self.stop_seq):
            return False
        tail = generated[-len(self.stop_seq):]
        return torch.equal(tail, self.stop_seq.to(input_ids.device))

class TTFTStreamer(BaseStreamer):
    """Captures time-to-first-token without interrupting generation."""
    def __init__(self):
        self.t_start: float = 0.0
        self.ttft_ms: float | None = None

    def put(self, value):
        # Called once per token — first call gives us TTFT
        if self.ttft_ms is None:
            self.ttft_ms = (time.perf_counter() - self.t_start) * 1000

    def end(self):
        pass
# ══════════════════════════════════════════════════════════════════════════════
# 1. DATASET — reproduce GemmaTuning.py's val split
# ══════════════════════════════════════════════════════════════════════════════
def load_val_set(path: str, n: Optional[int] = None):
    """Load JSONL and return the same 15 % val split used during training."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = path
    if not os.path.exists(dataset_path) and not os.path.isabs(path):
        dataset_path = os.path.join(script_dir, path)

    if not os.path.exists(dataset_path):
        print(f"Dataset file not found: {path}")
        print(f"Downloading {DATASET_REPO}/{DATASET_FILE}...")
        dataset_path = hf_hub_download(
            repo_id=DATASET_REPO,
            filename=DATASET_FILE,
            repo_type="dataset",
            local_dir=script_dir,
        )
        print(f"Dataset downloaded to: {dataset_path}")

    with open(dataset_path) as f:
        rows = [json.loads(l) for l in f if l.strip()]

    rng = random.Random(42)
    rng.shuffle(rows)  # same seed as GemmaTuning.py

    split = int(TRAIN_RATIO * len(rows))
    val = rows[split:]

    if n:
        val = val[:n]

    print(f"Val set: {len(val)} samples  (full dataset: {len(rows)})")
    return val


# ══════════════════════════════════════════════════════════════════════════════
# 2. TRT ENGINE (KV cache aware)
# ══════════════════════════════════════════════════════════════════════════════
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


class HFGemmaEngine:
    """Wraps a HuggingFace model with the same generate_timed() interface."""
    def __init__(self, model_name_or_path: str, tokenizer):
        self.tokenizer = tokenizer
        print(f"Loading HF model: {model_name_or_path}")

        # Patch config to remove hybrid cache conflict before loading
        config = AutoConfig.from_pretrained(model_name_or_path)
        config.cache_implementation = None
        config.use_cache = True

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        print(
            f"✓ HF model loaded  ({sum(p.numel() for p in self.model.parameters())/1e6:.1f}M params)"
        )

    def _check_stop(self, generated: list[int], stop_str: str = "[\\RESPONSE]") -> bool:
        if len(generated) < 3:
            return False
        tail = self.tokenizer.decode(generated[-6:], skip_special_tokens=True)
        return stop_str in tail

    def generate_timed(
        self, input_ids: torch.Tensor, max_new_tokens: int = MAX_OUTPUT_TOKENS_INFERENCE
    ):
        device = self.model.device
        ids = input_ids.to(device)
        attention_mask = torch.ones_like(ids)

        
        stop_sequence = self.tokenizer.encode("[\\RESPONSE]", add_special_tokens=False)
        # → [5643, 175325, 236842]

        stopping_criteria = StoppingCriteriaList([
            MultiTokenStopCriteria(stop_sequence, prompt_len=ids.shape[1])
        ])


        streamer = TTFTStreamer()
        streamer.t_start = time.perf_counter()

        
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                streamer=streamer,
                top_p=None,
                top_k=None,
                stopping_criteria=stopping_criteria,
                eos_token_id=None,       # ← disable single-token eos entirely
                pad_token_id=self.tokenizer.eos_token_id,
            )

        total_ms = (time.perf_counter() - streamer.t_start) * 1000
        ttft_ms = streamer.ttft_ms or total_ms

        n_new = output_ids.shape[1] - ids.shape[1]
        return output_ids.cpu(), ttft_ms, total_ms, n_new


# ══════════════════════════════════════════════════════════════════════════════
# 3. POWER / ENERGY  (Jetson: tegrastats or jtop)
# ══════════════════════════════════════════════════════════════════════════════
def _nvml_init_handle():
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetHandleByIndex(0), pynvml
    except Exception:
        return None, None


def _nvml_gpu_power_mw(handle, pynvml_mod) -> float:
    try:
        return float(pynvml_mod.nvmlDeviceGetPowerUsage(handle))
    except Exception:
        return 0.0


def _smi_gpu_power_w() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        val = out.splitlines()[0].strip()
        return float(val) if val not in ("[N/A]", "N/A", "") else 0.0
    except Exception:
        return 0.0


def _has_tegrastats() -> bool:
    try:
        subprocess.run(
            ["tegrastats", "--interval", "100", "--stop"],
            capture_output=True,
            timeout=2,
            check=False,
        )
        return True
    except Exception:
        return False


def _parse_tegrastats_total_power_mw(line: str) -> float:
    """
    Match Whisper benchmark behavior: sum all instantaneous rail readings.
    Example tokens: `VDD_IN 3376mW/3356mW`, `VDD_SOC 1003mW/1003mW`.
    """
    vals = [int(v) for v in re.findall(r"(\d+)mW/\d+mW", line)]
    return float(sum(vals)) if vals else 0.0


def _smi_process_mem_mb(pid: int) -> float:
    """GPU memory used by process `pid` via nvidia-smi --query-compute-apps."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = line.split(",")
            if len(parts) != 2:
                continue
            try:
                if int(parts[0].strip()) == pid:
                    return float(parts[1].strip())
            except ValueError:
                continue
    except Exception:
        pass
    return 0.0


def _current_process_gpu_mem_mb() -> float:
    """Best current estimate of this process GPU footprint."""
    smi_mb = _smi_process_mem_mb(_MY_PID)
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated() / 1e6
        reserved_mb = torch.cuda.memory_reserved() / 1e6
        return max(smi_mb, alloc_mb, reserved_mb)
    return smi_mb


class ProcessMemoryTracker:
    """Poll process GPU memory and keep peak observed value."""

    INTERVAL_S = 0.5

    def __init__(self):
        self._stop_evt = threading.Event()
        self._thread = None
        self._peak_mb = 0.0

    def _poll(self):
        while not self._stop_evt.is_set():
            self._peak_mb = max(self._peak_mb, _current_process_gpu_mem_mb())
            time.sleep(self.INTERVAL_S)

    def start(self):
        self._stop_evt.clear()
        self._peak_mb = _current_process_gpu_mem_mb()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def current_peak_mb(self) -> float:
        self._peak_mb = max(self._peak_mb, _current_process_gpu_mem_mb())
        return self._peak_mb

    def stop(self) -> float:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.current_peak_mb()


class PowerMonitor:
    """
    Matches Whisper benchmark power collection strategy:
      1) tegrastats summed-rail board power (Jetson primary)
      2) nvidia-smi GPU power.draw fallback
      3) NVML power fallback
    """

    def __init__(self, interval_ms: int = 100):
        self.interval = interval_ms / 1000.0
        self._readings: list[float] = []
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._disabled = False
        self._t_start = 0.0
        self._nvml_handle, self._pynvml = _nvml_init_handle()

        if _has_tegrastats():
            self._backend = "tegrastats"
            self._source = "tegrastats_board"
        elif _smi_gpu_power_w() > 0.0:
            self._backend = "nvidia-smi"
            self._source = "nvidia-smi_gpu"
        elif self._nvml_handle is not None:
            self._backend = "nvml"
            self._source = "nvml_gpu"
        else:
            self._backend = "none"
            self._source = "unavailable"

    def disable(self):
        self._disabled = True

    def _poll_tegrastats(self):
        proc = subprocess.Popen(
            ["tegrastats", "--interval", str(int(self.interval * 1000))],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                mw = _parse_tegrastats_total_power_mw(line)
                if mw > 0:
                    self._readings.append(mw)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                proc.kill()

    def _poll_smi(self):
        while not self._stop.is_set():
            w = _smi_gpu_power_w()
            if w > 0:
                self._readings.append(w * 1000.0)
            time.sleep(self.interval)

    def _poll_nvml(self):
        while not self._stop.is_set():
            mw = _nvml_gpu_power_mw(self._nvml_handle, self._pynvml)
            if mw > 0:
                self._readings.append(mw)
            time.sleep(self.interval)

    def start(self):
        self._readings.clear()
        self._stop.clear()
        self._t_start = time.perf_counter()
        if self._backend != "none" and not self._disabled:
            target = self._poll_tegrastats
            if self._backend == "nvidia-smi":
                target = self._poll_smi
            elif self._backend == "nvml":
                target = self._poll_nvml
            self._thread = threading.Thread(target=target, daemon=True)
            self._thread.start()

    def stop(self) -> tuple[Optional[float], str]:
        """Returns (mean_power_watts, source)."""
        if self._disabled:
            return None, self._source

        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

        if not self._readings:
            # One-shot fallback for short clips on command-based backends.
            if self._backend == "nvidia-smi":
                return _smi_gpu_power_w(), self._source
            if self._backend == "nvml" and self._nvml_handle is not None:
                return _nvml_gpu_power_mw(self._nvml_handle, self._pynvml) / 1000.0, self._source
            return None, self._source

        avg_watt = float(np.mean(self._readings)) / 1000.0
        if avg_watt <= 0.0:
            return None, self._source
        return avg_watt, self._source

    @property
    def available(self):
        return self._backend != "none" and not self._disabled

    @property
    def source(self):
        return self._source


# ══════════════════════════════════════════════════════════════════════════════
# 4. GPU MEMORY
# ══════════════════════════════════════════════════════════════════════════════
def gpu_peak_mb() -> float:
    torch.cuda.reset_peak_memory_stats()
    return 0.0  # call reset before inference


def gpu_current_peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**2


# ══════════════════════════════════════════════════════════════════════════════
# 5. JSON PARSING
# ══════════════════════════════════════════════════════════════════════════════
_RESP_RE = re.compile(r"\[RESPONSE\](.*?)\[\\*RESPONSE\]", re.DOTALL)


def extract_json(raw: str) -> Optional[dict]:
    m = _RESP_RE.search(raw)
    text = m.group(1).strip() if m else raw
    s, e = text.find("{"), text.rfind("}") + 1
    if s == -1 or e == 0:
        return None
    try:
        return json.loads(text[s:e])
    except json.JSONDecodeError:
        return None


def clean_response(obj):
    if isinstance(obj, dict):
        return {k: clean_response(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [clean_response(i) for i in obj]
    return obj


# ══════════════════════════════════════════════════════════════════════════════
# 6. ACCURACY METRICS
# ══════════════════════════════════════════════════════════════════════════════
def action_from_result(result: Optional[dict]) -> str:
    """
    Returns predicted tool/function identifier.

    Preferred schema:
      {"tool_calls": [{"name": "HassTurnOn", "input": {...}}]}
    Legacy fallback:
      {"actions": [{"action": "light.turn_on", ...}]}
    """
    if result is None:
        return "__invalid__"
    if "error" in result:
        return "error"
    tool_calls = result.get("tool_calls", [])
    if tool_calls:
        return tool_calls[0].get("name", "__no_tool_name_field__")

    actions = result.get("actions", [])
    if actions:
        return actions[0].get("action", "__no_action_field__")

    return "__no_tool_calls__"


def action_from_expected(row: dict) -> str:
    resp = row.get("response", {})
    if "error" in resp:
        return "error"
    tool_calls = resp.get("tool_calls", [])
    if tool_calls:
        return tool_calls[0].get("name", "__no_tool_name_field__")

    actions = resp.get("actions", [])
    if actions:
        return actions[0].get("action", "__no_action_field__")

    return "__no_tool_calls__"


def expected_tool_input(row: dict) -> dict:
    resp = row.get("response", {})
    tool_calls = resp.get("tool_calls", [])
    if tool_calls:
        tool_input = tool_calls[0].get("input", {})
        return tool_input if isinstance(tool_input, dict) else {}
    return {}


def tool_call_match(result: Optional[dict], row: dict) -> bool:
    exp_tool = action_from_expected(row)
    exp_input = expected_tool_input(row)

    if exp_tool == "error":
        return isinstance(result, dict) and ("error" in result)

    if result is None:
        return False

    tool_calls = result.get("tool_calls", [])
    if tool_calls:
        got_tool = tool_calls[0].get("name", "__no_tool_name_field__")
        if got_tool != exp_tool:
            return False
        got_input = tool_calls[0].get("input", {})
        if not isinstance(got_input, dict):
            got_input = {}
        for key, expected_val in exp_input.items():
            if key not in got_input:
                return False
            if expected_val is not None and got_input[key] != expected_val:
                return False
        return True

    actions = result.get("actions", [])
    if actions and not exp_input:
        return actions[0].get("action", "__no_action_field__") == exp_tool

    return False


def exact_json_match(result: Optional[dict], row: dict) -> bool:
    if result is None:
        return False
    expected = clean_response(row.get("response", {}))
    return result == expected


def fuzzy_scores(pred: str, ref: str):
    if not HAS_FUZZ:
        return None, None
    return fuzz.ratio(pred, ref) / 100.0, fuzz.partial_ratio(pred, ref) / 100.0


def levenshtein_norm(pred: str, ref: str) -> Optional[float]:
    if not HAS_LEV:
        return None
    dist = lev.distance(pred, ref)
    max_len = max(len(pred), len(ref), 1)
    return 1.0 - dist / max_len


def bleu_score(pred: str, ref: str) -> Optional[float]:
    if not HAS_BLEU:
        return None
    smooth = SmoothingFunction().method1
    return sentence_bleu([ref.split()], pred.split(), smoothing_function=smooth)


# ══════════════════════════════════════════════════════════════════════════════
# 7. SINGLE SAMPLE INFERENCE + MEASUREMENT
# ══════════════════════════════════════════════════════════════════════════════
def build_prompt(query: str) -> str:
    return (
        f"<start_of_turn>user\n"
        f"{SYSTEM_PROMPT}\n{query}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


@dataclass
class SampleResult:
    query: str
    raw: str
    result_json: Optional[dict]
    expected_json: dict
    ttft_ms: float
    total_ms: float
    n_input_tokens: int
    n_new_tokens: int
    gpu_peak_mb: float
    engine_mem_used_mb: float
    engine_mem_peak_mb: float
    power_w: Optional[float]  # mean board power during inference
    power_source: str
    action_ok: bool
    exact_match: bool
    valid_json: bool
    fuzz_ratio: Optional[float]
    fuzz_partial: Optional[float]
    lev_norm: Optional[float]
    bleu: Optional[float]


def run_sample(
    engine,
    tokenizer,
    row: dict,
    power_monitor: PowerMonitor,
    engine_mem_mb: float = 0.0,
) -> SampleResult:
    query = row["query"]
    prompt = build_prompt(query)

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = inputs["input_ids"]
    n_input = input_ids.shape[1]

    torch.cuda.reset_peak_memory_stats()
    power_monitor.start()

    output, ttft_ms, total_ms, n_new = engine.generate_timed(input_ids)

    power_w, power_source = power_monitor.stop()
    peak_mb = gpu_current_peak_mb()

    new_toks = output[0][n_input:]
    raw = tokenizer.decode(new_toks, skip_special_tokens=True).strip()

    result = extract_json(raw)
    expected = clean_response(row.get("response", {}))

    # Accuracy
    action_ok = tool_call_match(result, row)
    exact = exact_json_match(result, row)
    valid = result is not None

    pred_str = json.dumps(result) if result else raw
    ref_str = json.dumps(expected)

    fr, fp = fuzzy_scores(pred_str, ref_str)
    ln = levenshtein_norm(pred_str, ref_str)
    bl = bleu_score(pred_str, ref_str)

    return SampleResult(
        query=query,
        raw=raw,
        result_json=result,
        expected_json=expected,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        n_input_tokens=n_input,
        n_new_tokens=n_new,
        gpu_peak_mb=peak_mb,
        engine_mem_used_mb=engine_mem_mb,
        engine_mem_peak_mb=engine_mem_mb,
        power_w=power_w,
        power_source=power_source,
        action_ok=action_ok,
        exact_match=exact,
        valid_json=valid,
        fuzz_ratio=fr,
        fuzz_partial=fp,
        lev_norm=ln,
        bleu=bl,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 8. AGGREGATE STATS
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class BenchStats:
    label: str
    n: int
    # Timing
    ttft_mean: float
    total_mean: float
    tokens_per_s: float
    input_tok_per_s: float
    # Energy
    energy_per_sample_j: Optional[float]
    avg_power_w: Optional[float]
    joules_per_token: Optional[float]
    power_source: str
    # Memory
    gpu_mean_mb: float
    gpu_max_mb: float
    engine_mem_mean_mb: float
    engine_mem_peak_mb: float
    # Accuracy
    tool_acc: float
    exact_match: float
    valid_json: float
    fuzz_ratio: Optional[float]
    fuzz_partial: Optional[float]
    lev_norm: Optional[float]
    bleu: Optional[float]


def aggregate(label: str, results: list[SampleResult]) -> BenchStats:
    n = len(results)

    ttfts = [r.ttft_ms for r in results]
    totals = [r.total_ms for r in results]
    n_new = [r.n_new_tokens for r in results]
    n_in = [r.n_input_tokens for r in results]
    gpu_mbs = [r.gpu_peak_mb for r in results]
    engine_used = [r.engine_mem_used_mb for r in results]
    engine_peak = [r.engine_mem_peak_mb for r in results]
    powers = [r.power_w for r in results if r.power_w is not None]
    srcs = [r.power_source for r in results if r.power_source]

    avg_total = float(np.mean(totals))
    avg_n_new = float(np.mean(n_new))
    avg_n_in = float(np.mean(n_in))
    tps = avg_n_new / (avg_total / 1000.0) if avg_total > 0 else 0
    in_tps = avg_n_in / (avg_total / 1000.0) if avg_total > 0 else 0

    has_power = len(powers) > 0
    avg_power = float(np.mean(powers)) if has_power else None
    energy_per_sample = (avg_power * avg_total / 1000.0) if avg_power is not None else None
    j_per_tok = (
        energy_per_sample / avg_n_new
        if (energy_per_sample is not None and avg_n_new > 0)
        else None
    )

    fr_vals = [r.fuzz_ratio for r in results if r.fuzz_ratio is not None]
    fp_vals = [r.fuzz_partial for r in results if r.fuzz_partial is not None]
    ln_vals = [r.lev_norm for r in results if r.lev_norm is not None]
    bl_vals = [r.bleu for r in results if r.bleu is not None]

    return BenchStats(
        label=label,
        n=n,
        ttft_mean=float(np.mean(ttfts)),
        total_mean=avg_total,
        tokens_per_s=tps,
        input_tok_per_s=in_tps,
        energy_per_sample_j=energy_per_sample,
        avg_power_w=avg_power,
        joules_per_token=j_per_tok,
        power_source=(srcs[0] if srcs else "unavailable"),
        gpu_mean_mb=float(np.mean(gpu_mbs)),
        gpu_max_mb=float(np.max(gpu_mbs)),
        engine_mem_mean_mb=float(np.mean(engine_used)),
        engine_mem_peak_mb=float(np.max(engine_peak)),
        tool_acc=float(np.mean([r.action_ok for r in results])) * 100,
        exact_match=float(np.mean([r.exact_match for r in results])) * 100,
        valid_json=float(np.mean([r.valid_json for r in results])) * 100,
        fuzz_ratio=float(np.mean(fr_vals)) * 100 if fr_vals else None,
        fuzz_partial=float(np.mean(fp_vals)) * 100 if fp_vals else None,
        lev_norm=float(np.mean(ln_vals)) if ln_vals else None,
        bleu=float(np.mean(bl_vals)) if bl_vals else None,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 9. DISPLAY TABLE
# ══════════════════════════════════════════════════════════════════════════════
def _fmt(val, fmt: str = ".2f", na: str = "N/A") -> str:
    if val is None:
        return na
    return format(val, fmt)


def print_comparison(stats_list: list[BenchStats]):
    labels = [s.label for s in stats_list]
    col_w = max(24, max(len(l) for l in labels) + 2)
    row_w = 30
    total_w = row_w + col_w * len(labels)
    div = "─" * total_w

    def header():
        h = " " * row_w
        for l in labels:
            h += l.center(col_w)
        print(h)

    def row(name: str, vals: list, fmt: str = ".2f", na: str = "N/A"):
        line = f"  {name:<{row_w - 2}}"
        for v in vals:
            line += _fmt(v, fmt, na).rjust(col_w)
        print(line)

    print()
    print("=" * total_w)
    print("  GEMMA-270M HOME ASSISTANT — TRT BENCHMARK".center(total_w))
    print("=" * total_w)
    header()
    print(div)

    print("  ── Timing " + "─" * (total_w - 12))
    row("TTFT (ms)", [s.ttft_mean for s in stats_list], ".2f")
    row("Total infer (ms)", [s.total_mean for s in stats_list], ".2f")
    row("Output tokens/s", [s.tokens_per_s for s in stats_list], ".1f")
    row("Input tokens/s", [s.input_tok_per_s for s in stats_list], ".1f")

    print("  ── Energy " + "─" * (total_w - 12))
    row("Energy/sample J", [s.energy_per_sample_j for s in stats_list], ".4f")
    row("Avg board power W", [s.avg_power_w for s in stats_list], ".3f")
    row("Joules/token", [s.joules_per_token for s in stats_list], ".6f")
    print(
        f"  {'':<{row_w - 2}}source: {stats_list[0].power_source if stats_list else 'n/a'}"
    )

    print("  ── Memory " + "─" * (total_w - 12))
    row("GPU peak MB (mean)", [s.gpu_mean_mb for s in stats_list], ".1f")
    row("GPU peak MB (max)", [s.gpu_max_mb for s in stats_list], ".1f")
    row("Engine mem MB", [s.engine_mem_mean_mb for s in stats_list], ".0f")

    print("  ── Accuracy (higher = better) " + "─" * (total_w - 32))
    row("Tool+input acc (%)", [s.tool_acc for s in stats_list], ".2f")
    row("Exact JSON match (%)", [s.exact_match for s in stats_list], ".2f")
    row("Valid JSON (%)", [s.valid_json for s in stats_list], ".2f")
    row("FuzzyWuzzy ratio", [s.fuzz_ratio for s in stats_list], ".2f")
    row("FuzzyWuzzy partial", [s.fuzz_partial for s in stats_list], ".2f")
    row("Levenshtein (norm)", [s.lev_norm for s in stats_list], ".4f")
    row("BLEU", [s.bleu for s in stats_list], ".4f")

    print(div)
    print()


def _tool_input_diff(expected_json: dict, result_json: Optional[dict]) -> str:
    exp_tc = expected_json.get("tool_calls", []) if isinstance(expected_json, dict) else []
    exp_input = exp_tc[0].get("input", {}) if exp_tc else {}
    if not isinstance(exp_input, dict):
        exp_input = {}

    res = result_json if isinstance(result_json, dict) else {}
    got_tc = res.get("tool_calls", [])
    got_input = got_tc[0].get("input", {}) if got_tc else {}
    if not isinstance(got_input, dict):
        got_input = {}

    issues = []
    for key, expected_val in exp_input.items():
        if key not in got_input:
            issues.append(f"missing input.{key}")
        elif expected_val is not None and got_input[key] != expected_val:
            issues.append(f"input.{key}: expected={expected_val} got={got_input[key]}")

    if issues:
        return "; ".join(issues[:3])
    return "none"


def print_failures(results: list[SampleResult], n: int = 10):
    bad = [r for r in results if not r.action_ok]
    print(f"\n── Top {min(n, len(bad))} failures (tool/input mismatch) ──")
    for r in bad[:n]:
        exp_a = action_from_expected({"response": r.expected_json})
        got_a = action_from_result(r.result_json)
        reason = "tool name mismatch" if exp_a != got_a else f"input mismatch ({_tool_input_diff(r.expected_json, r.result_json)})"
        print(f"  Q  : {r.query}")
        print(f"  Exp: {exp_a}  |  Got: {got_a}")
        print(f"  Why: {reason}")
        print(f"  Raw: {r.raw[:120]}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# 10. MAIN
# ══════════════════════════════════════════════════════════════════════════════
def bench_engine(
    engine_path: str,
    tokenizer,
    val_rows: list[dict],
    power_monitor: PowerMonitor,
    label: str,
) -> tuple[BenchStats, list[SampleResult]]:

    engine = GemmaEngine(engine_path, tokenizer)
    mem_tracker = ProcessMemoryTracker()
    mem_tracker.start()
    engine_mem_mb = mem_tracker.current_peak_mb()
    print(f"Process GPU memory (initial): {engine_mem_mb:.0f} MB")

    # Warmup — 3 passes, not measured
    print("Warming up...")
    dummy = tokenizer("warmup", return_tensors="pt")
    for _ in range(3):
        engine.generate_timed(dummy["input_ids"], max_new_tokens=8)
    engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
    print(f"Process GPU memory (post-warmup): {engine_mem_mb:.0f} MB")
    print("Ready.\n")

    results: list[SampleResult] = []
    n = len(val_rows)

    for i, row in enumerate(val_rows):
        r = run_sample(engine, tokenizer, row, power_monitor, engine_mem_mb=engine_mem_mb)
        if i < 3:
            engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
            r.engine_mem_used_mb = engine_mem_mb
            r.engine_mem_peak_mb = engine_mem_mb
        results.append(r)
        if (i + 1) % 10 == 0 or (i + 1) == n:
            ok = sum(x.action_ok for x in results)
            avg = np.mean([x.total_ms for x in results])
            print(f"  [{i+1:4d}/{n}]  tool_input_acc={ok}/{i+1}  avg_ms={avg:.1f}")

    engine_mem_mb = max(engine_mem_mb, mem_tracker.stop())
    for r in results:
        r.engine_mem_peak_mb = max(r.engine_mem_peak_mb, engine_mem_mb)
        r.engine_mem_used_mb = max(r.engine_mem_used_mb, engine_mem_mb)

    stats = aggregate(label, results)
    return stats, results


def bench_hf_model(
    model_name_or_path: str,
    tokenizer,
    val_rows: list[dict],
    power_monitor: PowerMonitor,
    label: str,
) -> tuple[BenchStats, list[SampleResult]]:
    """Benchmark a native HuggingFace model (no TRT)."""
    engine = HFGemmaEngine(model_name_or_path, tokenizer)
    mem_tracker = ProcessMemoryTracker()
    mem_tracker.start()
    engine_mem_mb = mem_tracker.current_peak_mb()
    print(f"Process GPU memory (initial): {engine_mem_mb:.0f} MB")

    # Warmup — 3 passes, not measured
    print("Warming up HF model...")
    dummy = tokenizer("warmup", return_tensors="pt")
    for _ in range(3):
        engine.generate_timed(dummy["input_ids"], max_new_tokens=8)
    engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
    print(f"Process GPU memory (post-warmup): {engine_mem_mb:.0f} MB")
    print("Ready.\n")

    results: list[SampleResult] = []
    n = len(val_rows)

    for i, row in enumerate(val_rows):
        r = run_sample(engine, tokenizer, row, power_monitor, engine_mem_mb=engine_mem_mb)
        if i < 3:
            engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
            r.engine_mem_used_mb = engine_mem_mb
            r.engine_mem_peak_mb = engine_mem_mb
        results.append(r)
        if (i + 1) % 10 == 0 or (i + 1) == n:
            ok = sum(x.action_ok for x in results)
            avg = np.mean([x.total_ms for x in results])
            print(f"  [{i+1:4d}/{n}]  tool_input_acc={ok}/{i+1}  avg_ms={avg:.1f}")

    engine_mem_mb = max(engine_mem_mb, mem_tracker.stop())
    for r in results:
        r.engine_mem_peak_mb = max(r.engine_mem_peak_mb, engine_mem_mb)
        r.engine_mem_used_mb = max(r.engine_mem_used_mb, engine_mem_mb)

    stats = aggregate(label, results)
    return stats, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--engines",
        nargs="+",
        default=[ENGINE_PATH],
        help="One or more TRT engine paths (one column per engine)",
    )
    ap.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Display labels for each engine (default: filename)",
    )
    ap.add_argument(
        "--hf",
        action="store_true",
        default=True,
        help="Also benchmark the HF model from MODEL_REPO (default: on)",
    )
    ap.add_argument("--no-hf", action="store_true", help="Skip HF model benchmark")
    ap.add_argument("--no-trt", action="store_true", help="Skip HF model benchmark")

    ap.add_argument(
        "--hf-model",
        default=MODEL_DIR,
        help=f"HF model name/path to benchmark (default: {MODEL_DIR})",
    )
    ap.add_argument("--tokenizer", default=MODEL_DIR)
    ap.add_argument("--dataset", default=DATASET_FILE)
    ap.add_argument("--n", type=int, default=None, help="Cap val set at N samples")
    ap.add_argument(
        "--no-energy", action="store_true", help="Skip power / energy measurement"
    )
    ap.add_argument(
        "--failures",
        type=int,
        default=10,
        help="Print top-N action-mismatch failures (0 = off)",
    )
    args = ap.parse_args()

    run_hf = args.hf and not args.no_hf
    run_trt = not args.no_trt

    labels = args.labels or [os.path.basename(e) for e in args.engines]
    if len(labels) != len(args.engines):
        ap.error("--labels count must match --engines count")

    # Dataset
    val_rows = load_val_set(args.dataset, args.n)

    # Tokenizer
    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Power monitor
    monitor = PowerMonitor(interval_ms=100)
    if args.no_energy:
        monitor.disable()
    if not monitor.available:
        print("⚠  Power monitoring unavailable — energy columns will show N/A")

    # Run benchmark for each engine
    all_stats: list[BenchStats] = []
    all_results: list[list[SampleResult]] = []
    if run_trt:
        for engine_path, label in zip(args.engines, labels):
            print(f"\n{'='*60}")
            print(f"  Engine: {engine_path}  ({label})")
            print(f"{'='*60}")
            stats, results = bench_engine(engine_path, tokenizer, val_rows, monitor, label)
            all_stats.append(stats)
            all_results.append(results)

    # Run HF model benchmark
    if run_hf:
        hf_label = f"HF ({os.path.basename(args.hf_model)})"
        print(f"\n{'='*60}")
        print(f"  HF Model: {args.hf_model}  ({hf_label})")
        print(f"{'='*60}")
        stats, results = bench_hf_model(
            args.hf_model, tokenizer, val_rows, monitor, hf_label
        )
        all_stats.append(stats)
        all_results.append(results)

    # Display
    print_comparison(all_stats)

    # Failure dump for first engine
    if args.failures > 0:
        print_failures(all_results[0], n=args.failures)

    # Save JSON summary
    summary_path = "bench_results.json"
    import dataclasses

    with open(summary_path, "w") as f:
        json.dump([dataclasses.asdict(s) for s in all_stats], f, indent=2, default=str)
    print(f"Results saved → {summary_path}")


if __name__ == "__main__":
    main()
