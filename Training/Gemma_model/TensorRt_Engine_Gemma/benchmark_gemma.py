#!/usr/bin/env python3
"""
bench_gemma_trt.py — Benchmark fine-tuned Gemma TRT engine on the val split
─────────────────────────────────────────────────────────────────────────────
Metrics (matching whisper benchmark table style):
  Timing  : TTFT, Total infer, Tokens/s, Input tokens/s
  Energy  : Energy/sample J, Avg board power W, Joules/token  (via jtop / tegrastats)
  Memory  : GPU peak MB (mean, max)
  Accuracy: Exact-JSON match, Action accuracy, JSON validity,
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
from transformers import AutoTokenizer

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
    from config import ENGINE_PATH, MODEL_DIR, MAX_OUTPUT_TOKENS_INFERENCE, SYSTEM_PROMPT
except ImportError:
    ENGINE_PATH                = "gemma_thor-engine"
    MODEL_DIR                  = "output_model"
    MAX_OUTPUT_TOKENS_INFERENCE = 64
    SYSTEM_PROMPT = """Convert the user command into Home Assistant JSON.
Wrap output in [RESPONSE]...[\\RESPONSE]. Use {"error": "unsupported_command"} if unsupported.
"""

DATASET_FILE = "dataset_final_final.jsonl"
TRAIN_RATIO  = 0.85   # must match GemmaTuning.py


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATASET — reproduce GemmaTuning.py's val split
# ══════════════════════════════════════════════════════════════════════════════
def load_val_set(path: str, n: Optional[int] = None):
    """Load JSONL and return the same 15 % val split used during training."""
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]

    rng = random.Random(42)
    rng.shuffle(rows)                       # same seed as GemmaTuning.py

    split  = int(TRAIN_RATIO * len(rows))
    val    = rows[split:]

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
        self.stream    = torch.cuda.Stream()

        logger  = trt.Logger(trt.Logger.WARNING)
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
            kv_shape          = self.engine.get_tensor_shape("past_key_0")
            self.num_kv_heads = int(kv_shape[1])
            self.head_dim     = int(kv_shape[3])
            logits_shape      = self.engine.get_tensor_shape("logits")
            self.vocab_size   = int(logits_shape[-1])
            # Dummy buffer — TRT requires non-null address even for 0-length tensors
            self._kv_dummy = torch.zeros(1, dtype=torch.float32, device="cuda")
            print(f"✓ KV-cache engine: {self.n_kv_layers} layers, "
                  f"kv_heads={self.num_kv_heads}, head_dim={self.head_dim}, "
                  f"vocab={self.vocab_size}")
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
            print(f"✓ Legacy engine  input='{self.input_name}'  "
                  f"output='{self.output_name}'  vocab={self.vocab_size}")

    def _forward_legacy(self, ids_gpu: torch.Tensor) -> torch.Tensor:
        seq = ids_gpu.shape[1]
        out = torch.empty((1, seq, self.vocab_size), dtype=torch.float32, device="cuda")
        self.context.set_input_shape(self.input_name, (1, seq))
        self.context.set_tensor_address(self.input_name,  ids_gpu.data_ptr())
        self.context.set_tensor_address(self.output_name, out.data_ptr())
        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return out

    def _forward_kv(self, input_ids: torch.Tensor,
                    past_kv: list[torch.Tensor]
                    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        seq_len     = input_ids.shape[1]
        past_len    = past_kv[0].shape[2]
        present_len = past_len + seq_len

        self.context.set_input_shape("input_ids", (1, seq_len))
        self.context.set_tensor_address("input_ids", input_ids.data_ptr())

        dummy_addr = self._kv_dummy.data_ptr()
        for i in range(self.n_kv_layers):
            k, v = past_kv[i * 2], past_kv[i * 2 + 1]
            self.context.set_input_shape(f"past_key_{i}",   tuple(k.shape))
            self.context.set_input_shape(f"past_value_{i}", tuple(v.shape))
            self.context.set_tensor_address(f"past_key_{i}",   k.data_ptr() or dummy_addr)
            self.context.set_tensor_address(f"past_value_{i}", v.data_ptr() or dummy_addr)

        logits = torch.empty((1, 1, self.vocab_size),
                             dtype=torch.float32, device="cuda")
        self.context.set_tensor_address("logits", logits.data_ptr())

        present_kv = []
        for i in range(self.n_kv_layers):
            pk = torch.empty((1, self.num_kv_heads, present_len, self.head_dim),
                             dtype=torch.float32, device="cuda")
            pv = torch.empty((1, self.num_kv_heads, present_len, self.head_dim),
                             dtype=torch.float32, device="cuda")
            self.context.set_tensor_address(f"present_key_{i}",   pk.data_ptr())
            self.context.set_tensor_address(f"present_value_{i}", pv.data_ptr())
            present_kv.extend([pk, pv])

        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return logits, present_kv

    def _check_stop(self, generated: list[int], stop_str: str = "[\\RESPONSE]") -> bool:
        """Check if generated tokens end with the stop string."""
        if len(generated) < 3:
            return False
        tail = self.tokenizer.decode(generated[-6:], skip_special_tokens=True)
        return stop_str in tail

    def generate_timed(self, input_ids: torch.Tensor,
                       max_new_tokens: int = MAX_OUTPUT_TOKENS_INFERENCE):
        """
        Returns (output_ids_cpu, ttft_ms, total_ms, n_new_tokens).
        TTFT = time until first new token is produced.
        """
        eos_id  = self.tokenizer.eos_token_id
        ttft_ms = None
        t_start = time.perf_counter()

        if self.n_kv_layers == 0:
            # Legacy path
            current   = input_ids.to(dtype=torch.int64, device="cuda")
            generated = []
            for step in range(max_new_tokens):
                logits   = self._forward_legacy(current)
                next_tok = int(logits[0, -1, :].argmax())
                if step == 0:
                    ttft_ms = (time.perf_counter() - t_start) * 1000
                generated.append(next_tok)
                current = torch.cat(
                    [current, torch.tensor([[next_tok]], dtype=torch.int64, device="cuda")],
                    dim=1,
                )
                if next_tok == eos_id or self._check_stop(generated):
                    break
            total_ms = (time.perf_counter() - t_start) * 1000
            n_new    = current.shape[1] - input_ids.shape[1]
            return current.cpu(), ttft_ms or total_ms, total_ms, n_new

        # KV cache path
        ids = input_ids.to(dtype=torch.int64, device="cuda")
        past_kv = [
            torch.empty((1, self.num_kv_heads, 0, self.head_dim),
                        dtype=torch.float32, device="cuda")
            for _ in range(self.n_kv_layers * 2)
        ]

        generated   = []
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
        n_new    = len(generated)
        gen_t    = torch.tensor([generated], dtype=torch.int64)
        output   = torch.cat([input_ids.cpu(), gen_t], dim=1)
        return output, ttft_ms or total_ms, total_ms, n_new


# ══════════════════════════════════════════════════════════════════════════════
# 3. POWER / ENERGY  (Jetson: tegrastats or jtop)
# ══════════════════════════════════════════════════════════════════════════════
class PowerMonitor:
    """
    Polls tegrastats every 100 ms and averages GPU + CPU power.
    Falls back gracefully if tegrastats is unavailable.
    """
    def __init__(self, interval_ms: int = 100):
        self.interval   = interval_ms / 1000.0
        self._readings  : list[float] = []
        self._thread    : Optional[threading.Thread] = None
        self._stop      = threading.Event()
        self._available = self._check()

    def _check(self) -> bool:
        try:
            subprocess.run(
                ["tegrastats", "--interval", "100", "--stop"],
                capture_output=True, timeout=2
            )
            return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def _parse_power(self, line: str) -> Optional[float]:
        """
        tegrastats output contains fields like VDD_CPU_CV 1234mW/5678mW
        Sum all mW fields for total board power.
        """
        total = 0.0
        found = False
        for m in re.finditer(r"(\d+)mW/\d+mW", line):
            total += float(m.group(1))
            found  = True
        return total if found else None

    def _poll(self):
        proc = subprocess.Popen(
            ["tegrastats", "--interval", str(int(self.interval * 1000))],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        try:
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                w = self._parse_power(line.strip())
                if w is not None:
                    self._readings.append(w)
        finally:
            proc.terminate()
            proc.wait()

    def start(self):
        self._readings.clear()
        self._stop.clear()
        if self._available:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()

    def stop(self) -> Optional[float]:
        """Returns mean power in Watts (mW → W), or None."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if not self._readings:
            return None
        return float(np.mean(self._readings)) / 1000.0   # mW → W

    @property
    def available(self):
        return self._available


# ══════════════════════════════════════════════════════════════════════════════
# 4. GPU MEMORY
# ══════════════════════════════════════════════════════════════════════════════
def gpu_peak_mb() -> float:
    torch.cuda.reset_peak_memory_stats()
    return 0.0   # call reset before inference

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
    if result is None:
        return "__invalid__"
    if "error" in result:
        return "error"
    actions = result.get("actions", [])
    if not actions:
        return "__no_actions__"
    return actions[0].get("action", "__no_action_field__")

def action_from_expected(row: dict) -> str:
    resp = row.get("response", {})
    if "error" in resp:
        return "error"
    actions = resp.get("actions", [])
    if not actions:
        return "__no_actions__"
    return actions[0].get("action", "__no_action_field__")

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
    query:          str
    raw:            str
    result_json:    Optional[dict]
    expected_json:  dict
    ttft_ms:        float
    total_ms:       float
    n_input_tokens: int
    n_new_tokens:   int
    gpu_peak_mb:    float
    power_w:        Optional[float]   # mean board power during inference
    action_ok:      bool
    exact_match:    bool
    valid_json:     bool
    fuzz_ratio:     Optional[float]
    fuzz_partial:   Optional[float]
    lev_norm:       Optional[float]
    bleu:           Optional[float]


def run_sample(engine, tokenizer, row: dict,
               power_monitor: PowerMonitor) -> SampleResult:
    query  = row["query"]
    prompt = build_prompt(query)

    inputs     = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids  = inputs["input_ids"]
    n_input    = input_ids.shape[1]

    torch.cuda.reset_peak_memory_stats()
    power_monitor.start()

    output, ttft_ms, total_ms, n_new = engine.generate_timed(input_ids)

    power_w  = power_monitor.stop()
    peak_mb  = gpu_current_peak_mb()

    new_toks = output[0][n_input:]
    raw      = tokenizer.decode(new_toks, skip_special_tokens=True).strip()

    result   = extract_json(raw)
    expected = clean_response(row.get("response", {}))

    # Accuracy
    pred_action = action_from_result(result)
    exp_action  = action_from_expected(row)
    action_ok   = (pred_action == exp_action)
    exact       = exact_json_match(result, row)
    valid       = result is not None

    pred_str = json.dumps(result) if result else raw
    ref_str  = json.dumps(expected)

    fr, fp  = fuzzy_scores(pred_str, ref_str)
    ln      = levenshtein_norm(pred_str, ref_str)
    bl      = bleu_score(pred_str, ref_str)

    return SampleResult(
        query=query, raw=raw, result_json=result, expected_json=expected,
        ttft_ms=ttft_ms, total_ms=total_ms,
        n_input_tokens=n_input, n_new_tokens=n_new,
        gpu_peak_mb=peak_mb, power_w=power_w,
        action_ok=action_ok, exact_match=exact, valid_json=valid,
        fuzz_ratio=fr, fuzz_partial=fp, lev_norm=ln, bleu=bl,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 8. AGGREGATE STATS
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class BenchStats:
    label:         str
    n:             int
    # Timing
    ttft_mean:     float
    total_mean:    float
    tokens_per_s:  float
    input_tok_per_s: float
    # Energy
    energy_per_sample_j: Optional[float]
    avg_power_w:         Optional[float]
    joules_per_token:    Optional[float]
    # Memory
    gpu_mean_mb:   float
    gpu_max_mb:    float
    # Accuracy
    action_acc:    float
    exact_match:   float
    valid_json:    float
    fuzz_ratio:    Optional[float]
    fuzz_partial:  Optional[float]
    lev_norm:      Optional[float]
    bleu:          Optional[float]


def aggregate(label: str, results: list[SampleResult]) -> BenchStats:
    n = len(results)

    ttfts   = [r.ttft_ms    for r in results]
    totals  = [r.total_ms   for r in results]
    n_new   = [r.n_new_tokens for r in results]
    n_in    = [r.n_input_tokens for r in results]
    gpu_mbs = [r.gpu_peak_mb for r in results]
    powers  = [r.power_w for r in results if r.power_w is not None]

    avg_total  = float(np.mean(totals))
    avg_n_new  = float(np.mean(n_new))
    avg_n_in   = float(np.mean(n_in))
    tps        = avg_n_new / (avg_total / 1000.0) if avg_total > 0 else 0
    in_tps     = avg_n_in  / (avg_total / 1000.0) if avg_total > 0 else 0

    has_power       = len(powers) > 0
    avg_power       = float(np.mean(powers)) if has_power else None
    energy_per_s    = (avg_power * avg_total / 1000.0) if avg_power else None
    j_per_tok       = (energy_per_s / avg_n_new) if (energy_per_s and avg_n_new > 0) else None

    fr_vals  = [r.fuzz_ratio   for r in results if r.fuzz_ratio   is not None]
    fp_vals  = [r.fuzz_partial for r in results if r.fuzz_partial is not None]
    ln_vals  = [r.lev_norm     for r in results if r.lev_norm     is not None]
    bl_vals  = [r.bleu         for r in results if r.bleu         is not None]

    return BenchStats(
        label=label, n=n,
        ttft_mean=float(np.mean(ttfts)),
        total_mean=avg_total,
        tokens_per_s=tps,
        input_tok_per_s=in_tps,
        energy_per_sample_j=energy_per_s,
        avg_power_w=avg_power,
        joules_per_token=j_per_tok,
        gpu_mean_mb=float(np.mean(gpu_mbs)),
        gpu_max_mb=float(np.max(gpu_mbs)),
        action_acc=float(np.mean([r.action_ok   for r in results])) * 100,
        exact_match=float(np.mean([r.exact_match for r in results])) * 100,
        valid_json=float(np.mean([r.valid_json   for r in results])) * 100,
        fuzz_ratio   = float(np.mean(fr_vals)) * 100 if fr_vals else None,
        fuzz_partial = float(np.mean(fp_vals)) * 100 if fp_vals else None,
        lev_norm     = float(np.mean(ln_vals))        if ln_vals else None,
        bleu         = float(np.mean(bl_vals))        if bl_vals else None,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 9. DISPLAY TABLE
# ══════════════════════════════════════════════════════════════════════════════
def _fmt(val, fmt: str = ".2f", na: str = "N/A") -> str:
    if val is None:
        return na
    return format(val, fmt)

def print_comparison(stats_list: list[BenchStats]):
    labels   = [s.label for s in stats_list]
    col_w    = max(24, max(len(l) for l in labels) + 2)
    row_w    = 30
    total_w  = row_w + col_w * len(labels)
    div      = "─" * total_w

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
    row("TTFT (ms)",           [s.ttft_mean          for s in stats_list], ".2f")
    row("Total infer (ms)",    [s.total_mean          for s in stats_list], ".2f")
    row("Output tokens/s",     [s.tokens_per_s        for s in stats_list], ".1f")
    row("Input tokens/s",      [s.input_tok_per_s     for s in stats_list], ".1f")

    print("  ── Energy " + "─" * (total_w - 12))
    row("Energy/sample J",     [s.energy_per_sample_j for s in stats_list], ".4f")
    row("Avg board power W",   [s.avg_power_w         for s in stats_list], ".3f")
    row("Joules/token",        [s.joules_per_token    for s in stats_list], ".6f")

    print("  ── Memory " + "─" * (total_w - 12))
    row("GPU peak MB (mean)",  [s.gpu_mean_mb         for s in stats_list], ".1f")
    row("GPU peak MB (max)",   [s.gpu_max_mb          for s in stats_list], ".1f")

    print("  ── Accuracy (higher = better) " + "─" * (total_w - 32))
    row("Action acc (%)",      [s.action_acc          for s in stats_list], ".2f")
    row("Exact JSON match (%)",[s.exact_match         for s in stats_list], ".2f")
    row("Valid JSON (%)",      [s.valid_json          for s in stats_list], ".2f")
    row("FuzzyWuzzy ratio",    [s.fuzz_ratio          for s in stats_list], ".2f")
    row("FuzzyWuzzy partial",  [s.fuzz_partial        for s in stats_list], ".2f")
    row("Levenshtein (norm)",  [s.lev_norm            for s in stats_list], ".4f")
    row("BLEU",                [s.bleu                for s in stats_list], ".4f")

    print(div)
    print()


def print_failures(results: list[SampleResult], n: int = 10):
    bad = [r for r in results if not r.action_ok]
    print(f"\n── Top {min(n, len(bad))} failures (action mismatch) ──")
    for r in bad[:n]:
        exp_a = action_from_expected({"response": r.expected_json})
        print(f"  Q  : {r.query}")
        print(f"  Exp: {exp_a}  |  Got: {action_from_result(r.result_json)}")
        print(f"  Raw: {r.raw[:120]}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# 10. MAIN
# ══════════════════════════════════════════════════════════════════════════════
def bench_engine(engine_path: str, tokenizer,
                 val_rows: list[dict],
                 power_monitor: PowerMonitor,
                 label: str) -> tuple[BenchStats, list[SampleResult]]:

    engine = GemmaEngine(engine_path, tokenizer)

    # Warmup — 3 passes, not measured
    print("Warming up...")
    dummy = tokenizer("warmup", return_tensors="pt")
    for _ in range(3):
        engine.generate_timed(dummy["input_ids"], max_new_tokens=8)
    print("Ready.\n")

    results: list[SampleResult] = []
    n = len(val_rows)

    for i, row in enumerate(val_rows):
        r = run_sample(engine, tokenizer, row, power_monitor)
        results.append(r)
        if (i + 1) % 10 == 0 or (i + 1) == n:
            ok   = sum(x.action_ok for x in results)
            avg  = np.mean([x.total_ms for x in results])
            print(f"  [{i+1:4d}/{n}]  action_acc={ok}/{i+1}  avg_ms={avg:.1f}")

    stats = aggregate(label, results)
    return stats, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines",    nargs="+", default=[ENGINE_PATH],
                    help="One or more TRT engine paths (one column per engine)")
    ap.add_argument("--labels",     nargs="+", default=None,
                    help="Display labels for each engine (default: filename)")
    ap.add_argument("--tokenizer",  default=MODEL_DIR)
    ap.add_argument("--dataset",    default=DATASET_FILE)
    ap.add_argument("--n",          type=int, default=None,
                    help="Cap val set at N samples")
    ap.add_argument("--no-energy",  action="store_true",
                    help="Skip power / energy measurement")
    ap.add_argument("--failures",   type=int, default=10,
                    help="Print top-N action-mismatch failures (0 = off)")
    args = ap.parse_args()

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
        monitor._available = False
    if not monitor.available:
        print("⚠  Power monitoring unavailable — energy columns will show N/A")

    # Run benchmark for each engine
    all_stats   : list[BenchStats]        = []
    all_results : list[list[SampleResult]] = []

    for engine_path, label in zip(args.engines, labels):
        print(f"\n{'='*60}")
        print(f"  Engine: {engine_path}  ({label})")
        print(f"{'='*60}")
        stats, results = bench_engine(
            engine_path, tokenizer, val_rows, monitor, label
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
        json.dump(
            [dataclasses.asdict(s) for s in all_stats],
            f, indent=2, default=str
        )
    print(f"Results saved → {summary_path}")


if __name__ == "__main__":
    main()