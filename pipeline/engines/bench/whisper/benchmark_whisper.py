"""
Whisper Single-Batch Benchmark — Jetson Thor (CUDA)
=====================================================
Models   : whisper-tiny, small, medium, large-v3
Metrics  : Memory (GPU/CPU), Transcription Rate, Time-to-First-Token,
           WER, FuzzyWuzzy, Levenshtein Distance, Cosine Similarity, BLEU,
           Power/Voltage, GPU Utilization Median, Engine Memory Usage
Dataset  : openslr/librispeech_asr (clean/test)

Jetson Thor telemetry notes
────────────────────────────
  POWER
    tegrastats sums ALL SoC rails (CPU + GPU + DDR + IO) → inflated ~140 W.
    nvmlDeviceGetPowerUsage returns GPU-subsystem power only, matching the
    "Pwr:Usage/Cap" column in nvidia-smi.  That is the correct source here.

  ENGINE MEMORY
    nvmlDeviceGetComputeRunningProcesses().usedGpuMemory = 0 on Thor's unified
    memory architecture, despite nvidia-smi's process table showing real values.
    The process table uses a Jetson-side read path only accessible via the
    nvidia-smi --query-compute-apps subprocess.
    Strategy: call it ONCE after engine/model load (TRT allocations are static
    per-clip) rather than spinning a per-clip polling thread.

  GPU UTILIZATION
    tegrastats fires at its minimum cadence of 100 ms; whisper-tiny finishes in
    ~79 ms so the inference window closes before a sample arrives → 0 %.
    nvmlDeviceGetUtilizationRates polled at 10 ms gives the same register that
    nvidia-smi's "GPU-Util" column reads, at useful resolution for all models.
"""

import gc
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from threading import Thread, Event
from typing import List, Tuple, Optional

import numpy as np
import psutil
import soundfile as sf
import torch
import Levenshtein
from datasets import load_dataset, Audio
from fuzzywuzzy import fuzz
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    TextIteratorStreamer,
)
import evaluate
import re

_MY_PID = os.getpid()
_HAS_TEGRASTATS = None
_HAS_SMI_POWER = None
_HAS_SMI_UTIL = None
_HAS_SYSFS_UTIL = None

_trt_whisper_mod = None
def _get_trt_module():
    global _trt_whisper_mod
    if _trt_whisper_mod is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'trt_whisper', Path(__file__).parent / 'trt_whisper.py')
        _trt_whisper_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_trt_whisper_mod)
    return _trt_whisper_mod

warnings.filterwarnings("ignore")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.generation").setLevel(logging.ERROR)

torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)


# ── Config — sourced from the engines container's shared settings ────────────

from settings import WHISPER_MODELS, settings

# {tag: hf_id} — tags double as engine subdir names under whisper_engine_root
MODELS = dict(WHISPER_MODELS)
TRT_ENGINES_DIR = Path(str(settings.whisper_engine_root))

LANGUAGE       = settings.whisper_language
TASK           = settings.whisper_task
MAX_NEW_TOKENS = settings.whisper_max_new_tokens
DTYPE          = torch.float16
USE_TRT        = True

DATASET_PRESET = "librispeech_clean_test"

_PRESETS = {
    "librispeech_clean_test":  dict(name="openslr/librispeech_asr",  subset="clean",   split="test"),
    "librispeech_other_test":  dict(name="openslr/librispeech_asr",  subset="other",   split="test"),
    "librispeech_clean_train": dict(name="openslr/librispeech_asr",  subset="clean",   split="train.100"),
    "tedlium":                 dict(name="LIUM/tedlium",             subset="release3", split="test"),
    "mls_english":             dict(name="facebook/multilingual_librispeech", subset="english", split="test"),
    "esb_diagnostic":          dict(name="esb/diagnostic-dataset",   subset="librispeech", split="test"),
    "gigaspeech_xs":           dict(name="speechcolab/gigaspeech",   subset="xs",       split="validation"),
    "common_voice":            dict(name="mozilla-foundation/common_voice_17_0", subset="en", split="test"),
}

_p             = _PRESETS[DATASET_PRESET]
DATASET_NAME   = _p["name"]
DATASET_SUBSET = _p["subset"]
DATASET_SPLIT  = _p["split"]

NUM_SAMPLES    = 1000


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class SampleMetrics:
    audio_duration_s:    float
    ttft_s:              float
    total_infer_s:       float
    transcription_rate:  float
    tokens_per_sec:      float
    rtf:                 float
    gpu_mem_peak_mb:     float   # PyTorch allocator delta
    cpu_mem_delta_mb:    float
    fuzzy_ratio:         float
    fuzzy_partial:       float
    levenshtein_norm:    float
    cosine_sim:          float
    bleu:                float
    wer:                 float
    energy_j:            float
    avg_power_w:         float   # GPU power only (nvmlDeviceGetPowerUsage)
    avg_voltage_v:       float   # always 0 — NVML power path has no voltage
    joules_per_token:    float
    power_source:        str
    gpu_util_mean_pct:   float
    gpu_util_median_pct: float
    engine_mem_used_mb:  float   # process GPU memory from nvidia-smi (static per model)
    engine_mem_peak_mb:  float
    gpu_source:          str
    reference:           str
    prediction:          str


@dataclass
class ModelResult:
    model_id: str
    samples: List[SampleMetrics] = field(default_factory=list)

    def _avg(self, a): return float(np.mean([getattr(s, a) for s in self.samples]))
    def _std(self, a): return float(np.std ([getattr(s, a) for s in self.samples]))
    def _max(self, a): return float(np.max ([getattr(s, a) for s in self.samples]))

    def summary(self) -> dict:
        return {
            "model":     self.model_id,
            "n_samples": len(self.samples),
            "timing": {
                "ttft_ms_mean":           round(self._avg("ttft_s") * 1000, 2),
                "ttft_ms_std":            round(self._std("ttft_s") * 1000, 2),
                "total_infer_ms_mean":    round(self._avg("total_infer_s") * 1000, 2),
                "total_infer_ms_std":     round(self._std("total_infer_s") * 1000, 2),
                "transcription_rate_cps": round(self._avg("transcription_rate"), 2),
                "tokens_per_sec_mean":    round(self._avg("tokens_per_sec"), 2),
                "rtf_mean":               round(self._avg("rtf"), 4),
            },
            "memory": {
                "gpu_peak_mb_mean":       round(self._avg("gpu_mem_peak_mb"), 1),
                "gpu_peak_mb_max":        round(self._max("gpu_mem_peak_mb"), 1),
                "cpu_delta_mb_mean":      round(self._avg("cpu_mem_delta_mb"), 1),
                "engine_mem_used_mb_mean":round(self._avg("engine_mem_used_mb"), 1),
                "engine_mem_peak_mb_max": round(self._max("engine_mem_peak_mb"), 1),
            },
            "gpu": {
                "util_mean_pct":   round(self._avg("gpu_util_mean_pct"), 2),
                "util_median_pct": round(float(np.median(
                    [s.gpu_util_median_pct for s in self.samples])), 2),
                "util_source":     self.samples[0].gpu_source if self.samples else "n/a",
            },
            "energy": {
                "energy_j_mean":      round(self._avg("energy_j"), 4),
                "energy_j_total":     round(sum(s.energy_j for s in self.samples), 4),
                "avg_power_w_mean":   round(self._avg("avg_power_w"), 3),
                "joules_per_token":   round(self._avg("joules_per_token"), 6),
                "power_source":       self.samples[0].power_source if self.samples else "n/a",
            },
            "accuracy": {
                "wer_pct":           round(self._avg("wer") * 100, 3),
                "fuzzy_ratio":       round(self._avg("fuzzy_ratio"), 2),
                "fuzzy_partial":     round(self._avg("fuzzy_partial"), 2),
                "levenshtein_norm":  round(self._avg("levenshtein_norm"), 4),
                "cosine_similarity": round(self._avg("cosine_sim"), 4),
                "bleu":              round(self._avg("bleu"), 4),
            },
        }


# ── Accuracy helpers ──────────────────────────────────────────────────────────

_smoother   = SmoothingFunction().method4
_wer_metric = evaluate.load("wer")

def _cosine_sim(ref: str, hyp: str) -> float:
    try:
        vecs = TfidfVectorizer().fit_transform([ref, hyp])
        return float(cosine_similarity(vecs[0], vecs[1])[0, 0])
    except Exception:
        return 0.0

def _bleu(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    if not r or not h:
        return 0.0
    return float(sentence_bleu([r], h, smoothing_function=_smoother))

def _levenshtein_norm(ref: str, hyp: str) -> float:
    dist    = Levenshtein.distance(ref, hyp)
    max_len = max(len(ref), len(hyp), 1)
    return 1.0 - dist / max_len

def compute_accuracy(ref: str, hyp: str) -> dict:
    return {
        "fuzzy_ratio":      float(fuzz.ratio(ref, hyp)),
        "fuzzy_partial":    float(fuzz.partial_ratio(ref, hyp)),
        "levenshtein_norm": _levenshtein_norm(ref, hyp),
        "cosine_sim":       _cosine_sim(ref, hyp),
        "bleu":             _bleu(ref, hyp),
        "wer":              float(_wer_metric.compute(predictions=[hyp], references=[ref])),
    }


# ── Basic helpers ─────────────────────────────────────────────────────────────

def _gpu_alloc_mb(device) -> float:
    return torch.cuda.memory_allocated(device) / 1e6

def _cpu_rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


# ── NVML helpers ──────────────────────────────────────────────────────────────

def _nvml_init_handle():
    """Return (handle, pynvml) or (None, None)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetHandleByIndex(0), pynvml
    except Exception:
        return None, None


def _nvml_gpu_power_mw(handle, pynvml_mod) -> float:
    """
    GPU-subsystem power in mW via nvmlDeviceGetPowerUsage.
    Matches the 'Pwr:Usage/Cap' column in nvidia-smi exactly.
    On Thor this is GPU-only (not full SoC), consistent with bench_gemma.
    """
    try:
        return float(pynvml_mod.nvmlDeviceGetPowerUsage(handle))
    except Exception:
        return 0.0


def _nvml_gpu_util_pct(handle, pynvml_mod) -> float:
    """
    GPU SM utilization % via nvmlDeviceGetUtilizationRates.
    This is the same register that nvidia-smi's 'GPU-Util' column reads.
    Returns -1.0 if unsupported.
    """
    try:
        u = pynvml_mod.nvmlDeviceGetUtilizationRates(handle)
        return float(u.gpu)
    except Exception:
        return -1.0


def _smi_process_mem_mb(pid: int) -> float:
    """
    GPU memory used by process `pid` via nvidia-smi --query-compute-apps.

    On Jetson Thor, nvmlDeviceGetComputeRunningProcesses().usedGpuMemory
    returns 0 for all processes (unified memory architecture).  However,
    'nvidia-smi --query-compute-apps' reads the process memory correctly
    — it is what populates the GPU Memory column in the process table:
        python   2006MiB

    Typical latency: 50–150 ms on Jetson.  Call once per model load, not
    once per clip, to avoid adding overhead to the inference timing loop.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
        for line in out.strip().splitlines():
            parts = line.split(",")
            if len(parts) == 2:
                try:
                    if int(parts[0].strip()) == pid:
                        return float(parts[1].strip())
                except ValueError:
                    pass
    except Exception:
        pass
    return 0.0


def _current_process_gpu_mem_mb(device: torch.device) -> float:
    """
    Best current estimate of this process's GPU footprint.

    On Thor, `nvidia-smi --query-compute-apps` is the authoritative source for
    process memory, but it lags slightly during model compile / warmup / first
    decode. We therefore take the max of the current nvidia-smi reading and the
    live torch allocator footprint so the benchmark doesn't under-report while
    the process is still settling.
    """
    smi_mb = _smi_process_mem_mb(_MY_PID)
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated(device) / 1e6
        reserved_mb = torch.cuda.memory_reserved(device) / 1e6
        return max(smi_mb, alloc_mb, reserved_mb)
    return smi_mb


class ProcessMemoryTracker:
    """
    Low-overhead process GPU memory tracker.

    Polls nvidia-smi periodically across the entire per-model benchmark and keeps
    the peak observed value for this Python process. This is more faithful than
    a single snapshot because torch.compile, warmup, and first real decodes can
    all grow the footprint over time.
    """

    INTERVAL_S = 0.5

    def __init__(self, device: torch.device, pid: int = _MY_PID):
        self._device = device
        self._pid = pid
        self._stop_evt = Event()
        self._thread = None
        self._peak_mb = 0.0

    def _poll(self):
        while not self._stop_evt.is_set():
            self._peak_mb = max(self._peak_mb, _current_process_gpu_mem_mb(self._device))
            time.sleep(self.INTERVAL_S)

    def start(self):
        self._stop_evt.clear()
        self._peak_mb = _current_process_gpu_mem_mb(self._device)
        self._thread = Thread(target=self._poll, daemon=True)
        self._thread.start()

    def current_peak_mb(self) -> float:
        self._peak_mb = max(self._peak_mb, _current_process_gpu_mem_mb(self._device))
        return self._peak_mb

    def stop(self) -> float:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        return self.current_peak_mb()


def _has_tegrastats() -> bool:
    global _HAS_TEGRASTATS
    if _HAS_TEGRASTATS is not None:
        return _HAS_TEGRASTATS
    try:
        subprocess.run(["tegrastats", "--interval", "100", "--stop"],
                       capture_output=True, timeout=2, check=False)
        _HAS_TEGRASTATS = True
    except Exception:
        _HAS_TEGRASTATS = False
    return _HAS_TEGRASTATS


def _parse_tegrastats_total_power_mw(line: str) -> float:
    """
    Match Gemma benchmark behavior: sum all instantaneous rail readings.
    Example tokens: `VDD_GPU 1976mW/1976mW`, `VIN 20588mW/20588mW`.
    """
    vals = [int(v) for v in re.findall(r"(\d+)mW/\d+mW", line)]
    return float(sum(vals)) if vals else 0.0


def _parse_tegrastats_gpu_util_pct(line: str) -> float:
    """
    Parse GPU utilization from tegrastats GR3D_FREQ token.
    Supports common forms:
      - GR3D_FREQ 42%
      - GR3D_FREQ 42%@1109
    """
    match = re.search(r"GR3D_FREQ\s+(\d+)%", line)
    if match:
        return float(match.group(1))
    return -1.0


def _smi_gpu_power_w() -> float:
    """One-shot GPU power query via nvidia-smi; returns Watts."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=power.draw",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        val = out.splitlines()[0].strip()
        return float(val) if val not in ("[N/A]", "N/A", "") else 0.0
    except Exception:
        return 0.0


def _smi_gpu_util_pct() -> float:
    """One-shot GPU utilization query via nvidia-smi; returns percent or -1."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        val = out.splitlines()[0].strip()
        return float(val) if val not in ("[N/A]", "N/A", "") else -1.0
    except Exception:
        return -1.0


def _has_smi_power() -> bool:
    global _HAS_SMI_POWER
    if _HAS_SMI_POWER is None:
        _HAS_SMI_POWER = (_smi_gpu_power_w() > 0.0)
    return _HAS_SMI_POWER


def _has_smi_util() -> bool:
    global _HAS_SMI_UTIL
    if _HAS_SMI_UTIL is None:
        _HAS_SMI_UTIL = (_smi_gpu_util_pct() >= 0.0)
    return _HAS_SMI_UTIL


def _sysfs_gpu_util_pct() -> float:
    """Read GPU utilization from Jetson sysfs devfreq load nodes."""
    candidates = (
        "/sys/devices/platform/gpu.0/load",
        "/sys/devices/gpu.0/load",
        "/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/load",
    )
    for path in candidates:
        try:
            raw = Path(path).read_text().strip()
            if raw == "":
                continue
            val = float(raw)
            # Jetson load is typically 0..1000 (permille); older stacks may be 0..100.
            if val > 100.0:
                val /= 10.0
            return max(0.0, min(100.0, val))
        except Exception:
            continue
    return -1.0


def _has_sysfs_util() -> bool:
    global _HAS_SYSFS_UTIL
    if _HAS_SYSFS_UTIL is None:
        _HAS_SYSFS_UTIL = (_sysfs_gpu_util_pct() >= 0.0)
    return _HAS_SYSFS_UTIL


# ── Power sampler ─────────────────────────────────────────────────────────────

class PowerSampler:
    """
        Polls Jetson power telemetry during a clip.

        Backend priority:
            1. tegrastats      -> board power from summed rail mW (Gemma benchmark style)
            2. nvidia-smi      -> GPU-only power.draw fallback
            3. pynvml          -> GPU-only fallback if available

        Short-clip fallback: if we only capture one sample, use avg_power × elapsed
        instead of returning 0 J.
    """

    INTERVAL_S = 0.050   # 50 ms

    def __init__(self):
        self._stop_evt = Event()
        self._samples: list = []   # (timestamp_s, power_mw)
        self._thread   = None
        self._t_start  = 0.0
        self._nvml_handle, self._pynvml = _nvml_init_handle()
        if _has_tegrastats():
            self._backend = "tegrastats"
            self._source = "tegrastats_board"
        elif _has_smi_power():
            self._backend = "nvidia-smi"
            self._source = "nvidia-smi_gpu"
        elif self._nvml_handle is not None:
            self._backend = "nvml"
            self._source = "nvml_gpu"
        else:
            self._backend = "none"
            self._source = "unavailable"

    def _poll_tegrastats(self):
        proc = subprocess.Popen(
            ["tegrastats", "--interval", str(int(self.INTERVAL_S * 1000))],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            for line in proc.stdout:
                if self._stop_evt.is_set():
                    break
                mw = _parse_tegrastats_total_power_mw(line)
                if mw > 0.0:
                    self._samples.append((time.perf_counter(), mw))
        finally:
            proc.terminate()
            proc.wait()

    def _poll_smi(self):
        while not self._stop_evt.is_set():
            w = _smi_gpu_power_w()
            if w > 0.0:
                self._samples.append((time.perf_counter(), w * 1000.0))
            time.sleep(self.INTERVAL_S)

    def _poll(self):
        while not self._stop_evt.is_set():
            mw = _nvml_gpu_power_mw(self._nvml_handle, self._pynvml)
            self._samples.append((time.perf_counter(), mw))
            time.sleep(self.INTERVAL_S)

    def start(self):
        self._stop_evt.clear()
        self._samples.clear()
        self._t_start = time.perf_counter()
        if self._backend == "none":
            return
        target = self._poll
        if self._backend == "tegrastats":
            target = self._poll_tegrastats
        elif self._backend == "nvidia-smi":
            target = self._poll_smi
        self._thread = Thread(target=target, daemon=True)
        self._thread.start()

    def stop(self) -> tuple:
        """Returns (joules, avg_watts, source_str)."""
        t_stop = time.perf_counter()
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2.0)

        elapsed_s = max(t_stop - self._t_start, 1e-9)

        if not self._samples:
            # One-shot fallback for very short clips on command-based backends.
            if self._backend == "nvidia-smi":
                avg_watt = _smi_gpu_power_w()
                return avg_watt * elapsed_s, avg_watt, self._source
            return 0.0, 0.0, self._source

        mw_arr   = np.array([s[1] for s in self._samples])
        avg_watt = float(mw_arr.mean() / 1000.0)

        if len(self._samples) < 2:
            # Sub-100 ms clip: use power × elapsed as energy estimate
            joules = avg_watt * elapsed_s
        else:
            times  = np.array([s[0] for s in self._samples])
            joules = float(np.trapz(mw_arr / 1000.0, times))

        return joules, avg_watt, self._source


# ── GPU sampler ───────────────────────────────────────────────────────────────

class GPUSampler:
    """
    GPU utilization + PyTorch-allocator memory sampler.

    Utilization
    ───────────
    Priority order:
      1) nvmlDeviceGetUtilizationRates (same register as nvidia-smi GPU-Util)
      2) nvidia-smi --query-gpu=utilization.gpu
      3) Jetson sysfs GPU load (/sys/.../gpu.0/load)
      4) tegrastats GR3D_FREQ fallback

    On some Jetson builds, NVML utilization is unsupported and nvidia-smi
    returns [N/A]. In that case sysfs/tegrastats keep utilization metrics alive.

    Memory
    ──────
    torch.cuda.memory_allocated() at 5 ms for PyTorch allocator tracking.
    TRT engine memory is NOT tracked here — it is measured once per model
    after engine load via _smi_process_mem_mb() and passed in as a constant
    per-clip value (engine_mem_mb parameter in _run_clip).
    """

    UTIL_INTERVAL_S = 0.020   # 20 ms; nvidia-smi fallback is subprocess-based
    MEM_INTERVAL_S  = 0.005   # 5 ms  — torch.cuda call is ~µs

    def __init__(self, device=None):
        self._stop_evt    = Event()
        self._thread_util = None
        self._thread_mem  = None
        self._util:   list = []   # (ts, pct)
        self._mem_mb: list = []   # (ts, mb)
        self._device = device or (torch.device("cuda")
                                   if torch.cuda.is_available()
                                   else torch.device("cpu"))

        self._nvml_handle, self._pynvml = _nvml_init_handle()
        self._util_ok = False
        self._util_backend = "none"
        if self._nvml_handle is not None:
            # Test call: check that utilization rates are supported
            val = _nvml_gpu_util_pct(self._nvml_handle, self._pynvml)
            self._util_ok = (val >= 0.0)
            if self._util_ok:
                self._util_backend = "nvml"

        if not self._util_ok and _has_smi_util():
            self._util_ok = True
            self._util_backend = "nvidia-smi"

        if not self._util_ok and _has_sysfs_util():
            self._util_ok = True
            self._util_backend = "sysfs"

        if not self._util_ok and _has_tegrastats():
            self._util_ok = True
            self._util_backend = "tegrastats"

        if self._util_backend == "nvml":
            self._source = "nvml_util+torch_mem"
        elif self._util_backend == "nvidia-smi":
            self._source = "nvidia-smi_util+torch_mem"
        elif self._util_backend == "sysfs":
            self._source = "sysfs_util+torch_mem"
        elif self._util_backend == "tegrastats":
            self._source = "tegrastats_util+torch_mem"
        else:
            self._source = "torch_mem_only"

    def _poll_util_tegrastats(self):
        proc = subprocess.Popen(
            ["tegrastats", "--interval", "100"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            for line in proc.stdout:
                if self._stop_evt.is_set():
                    break
                val = _parse_tegrastats_gpu_util_pct(line)
                if val >= 0.0:
                    self._util.append((time.perf_counter(), val))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                proc.kill()

    def _poll_util(self):
        while not self._stop_evt.is_set():
            if self._util_backend == "nvml":
                val = _nvml_gpu_util_pct(self._nvml_handle, self._pynvml)
            elif self._util_backend == "nvidia-smi":
                val = _smi_gpu_util_pct()
            elif self._util_backend == "sysfs":
                val = _sysfs_gpu_util_pct()
            else:
                val = -1.0
            if val >= 0.0:
                self._util.append((time.perf_counter(), val))
            time.sleep(self.UTIL_INTERVAL_S)

    def _poll_mem(self):
        while not self._stop_evt.is_set():
            if torch.cuda.is_available():
                mb = torch.cuda.memory_allocated(self._device) / 1e6
                self._mem_mb.append((time.perf_counter(), mb))
            time.sleep(self.MEM_INTERVAL_S)

    def start(self):
        self._stop_evt.clear()
        self._util.clear()
        self._mem_mb.clear()

        if self._util_ok:
            target = self._poll_util
            if self._util_backend == "tegrastats":
                target = self._poll_util_tegrastats
            self._thread_util = Thread(target=target, daemon=True)
            self._thread_util.start()

        if torch.cuda.is_available():
            self._thread_mem = Thread(target=self._poll_mem, daemon=True)
            self._thread_mem.start()

    def stop(self) -> tuple:
        """
        Returns (util_mean_pct, util_median_pct,
                 torch_mem_median_mb, torch_mem_peak_mb, source).
        Note: torch_mem values reflect PyTorch allocator only (not TRT).
        TRT engine memory is tracked separately via _smi_process_mem_mb().
        """
        self._stop_evt.set()
        for t in (self._thread_util, self._thread_mem):
            if t is not None:
                t.join(timeout=2.0)

        # Torch allocator peak (PyTorch only; does not include TRT)
        cuda_hwm = (torch.cuda.max_memory_allocated(self._device) / 1e6
                    if torch.cuda.is_available() else 0.0)
        if self._mem_mb:
            vals       = np.array([m for _, m in self._mem_mb])
            mem_median = float(np.median(vals))
            mem_peak   = float(max(np.max(vals), cuda_hwm))
        else:
            mem_median = 0.0
            mem_peak   = cuda_hwm

        # GPU utilization
        if self._util:
            util_vals   = np.array([u for _, u in self._util])
            util_mean   = float(np.mean(util_vals))
            util_median = float(np.median(util_vals))
        else:
            util_mean = util_median = -1.0

        return util_mean, util_median, mem_median, mem_peak, self._source


# ── Environment check ─────────────────────────────────────────────────────────

def print_environment_checks():
    print("[Env] Checking telemetry sources …")

    # nvidia-smi GPU row
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=name,power.draw,utilization.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.STDOUT, text=True, timeout=3).strip()
        print(f"[Env] nvidia-smi GPU         : {out}")
    except Exception as e:
        print(f"[Env] nvidia-smi GPU         : unavailable ({e})")

    # nvidia-smi process table
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.STDOUT, text=True, timeout=5).strip()
        print(f"[Env] nvidia-smi proc table  : {out[:140] or '(empty — no compute processes)'}")
    except Exception as e:
        print(f"[Env] nvidia-smi proc table  : unavailable ({e})")

    # NVML power + util check
    h, pnv = _nvml_init_handle()
    if h is not None:
        pwr_mw = _nvml_gpu_power_mw(h, pnv)
        util   = _nvml_gpu_util_pct(h, pnv)
        print(f"[Env] NVML power             : {pwr_mw/1000:.2f} W  "
              f"(nvmlDeviceGetPowerUsage → GPU only)")
        print(f"[Env] NVML util              : {util:.0f}%  "
              f"({'OK' if util >= 0 else 'unsupported'})")
    else:
        print("[Env] NVML                   : unavailable")

    print(f"[Env] tegrastats             : {'available' if _has_tegrastats() else 'unavailable'}")
    print(f"[Env] nvidia-smi power       : {_smi_gpu_power_w():.2f} W")
    sysfs_u = _sysfs_gpu_util_pct()
    print(f"[Env] sysfs gpu util        : {sysfs_u:.1f}%" if sysfs_u >= 0 else
          "[Env] sysfs gpu util        : unavailable")

    # nvidia-smi process mem for current PID
    proc_mb = _smi_process_mem_mb(_MY_PID)
    print(f"[Env] smi proc mem PID {_MY_PID}  : {proc_mb:.1f} MB  "
          f"(0 expected if no model loaded yet)")

    # torch.cuda baseline
    if torch.cuda.is_available():
        a = torch.cuda.memory_allocated() / 1e6
        r = torch.cuda.memory_reserved() / 1e6
        print(f"[Env] torch.cuda             : allocated={a:.1f} MB  reserved={r:.1f} MB")


# ── Inference ─────────────────────────────────────────────────────────────────

class WhisperHF:
    """HF Whisper runner aligned with TRT server naming (`transcribe`)."""

    def __init__(
        self,
        model_id: str,
        device: torch.device,
        max_new_tokens: int = MAX_NEW_TOKENS,
        language: str = LANGUAGE,
        task: str = TASK,
    ):
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.language = language
        self.task = task

        self.processor = WhisperProcessor.from_pretrained(model_id)
        model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=DTYPE, low_cpu_mem_usage=True).to(device)
        model.eval()
        model.generation_config.max_length = None
        self.model = torch.compile(model, mode="reduce-overhead", fullgraph=False)

    def warmup(self, warmup: list):
        for ws in warmup:
            raw = ws["audio"]
            wb = raw.get("bytes") or open(raw["path"], "rb").read()
            wa, wsr = sf.read(io.BytesIO(wb), dtype="float32", always_2d=False)
            if wa.ndim > 1:
                wa = wa.mean(axis=1)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE):
                fi = self.processor(wa, sampling_rate=wsr, return_tensors="pt") \
                    .input_features.to(self.device, dtype=DTYPE)
                self.model.generate(
                    fi,
                    language=self.language,
                    task=self.task,
                    max_new_tokens=32,
                )
        torch.cuda.synchronize(self.device)

    def transcribe(
        self,
        audio_array: np.ndarray,
        sampling_rate: int,
    ) -> Tuple[str, float, float, int]:
        inputs = self.processor(
            audio_array,
            sampling_rate=sampling_rate,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(self.device, dtype=DTYPE)

        streamer = TextIteratorStreamer(
            self.processor.tokenizer,
            skip_special_tokens=True,
            skip_prompt=True,
        )
        gen_kwargs = dict(
            input_features=input_features,
            language=self.language,
            task=self.task,
            max_new_tokens=self.max_new_tokens,
            streamer=streamer,
        )

        ttft_s = None
        chunks = []
        n_tokens = 0

        def _gen():
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                self.model.generate(**gen_kwargs)

        thread = Thread(target=_gen, daemon=True)
        torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()
        thread.start()

        for chunk in streamer:
            if ttft_s is None:
                torch.cuda.synchronize(self.device)
                ttft_s = time.perf_counter() - t_start
            chunks.append(chunk)
            n_tokens += len(self.processor.tokenizer.encode(chunk, add_special_tokens=False))

        thread.join()
        torch.cuda.synchronize(self.device)
        total_s = time.perf_counter() - t_start
        return "".join(chunks).strip(), (ttft_s or total_s), total_s, n_tokens

class WhisperTRTBenchmark:
    """TRT Whisper runner aligned with server naming (`transcribe`)."""

    def __init__(
        self,
        model_id: str,
        engine_dir: Path,
        device: torch.device,
        max_new_tokens: int = MAX_NEW_TOKENS,
        language: str = LANGUAGE,
        task: str = TASK,
    ):
        self.device = device
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.runner = _get_trt_module().WhisperTRT(
            engine_dir=engine_dir,
            processor=self.processor,
            device=device,
            max_new_tokens=max_new_tokens,
            language=language,
            task=task,
        )

    def warmup(self, warmup: list):
        for ws in warmup:
            raw = ws["audio"]
            wb = raw.get("bytes") or open(raw["path"], "rb").read()
            wa, wsr = sf.read(io.BytesIO(wb), dtype="float32", always_2d=False)
            if wa.ndim > 1:
                wa = wa.mean(axis=1)
            self.transcribe(wa, wsr)
        torch.cuda.synchronize(self.device)

    def transcribe(self, audio_array: np.ndarray, sampling_rate: int):
        return self.runner.transcribe(audio_array, sampling_rate)
# ── Per-clip runner ───────────────────────────────────────────────────────────

def _run_clip(
    sample: dict,
    transcribe_fn,
    device: torch.device,
    engine_mem_mb: float,      # pre-measured via _smi_process_mem_mb(); stable per model
) -> SampleMetrics:
    """
    Decode audio, run transcribe_fn, collect telemetry, return SampleMetrics.

    engine_mem_mb is passed in rather than sampled here because:
      - TRT allocations are static after engine load (no per-clip variation)
      - _smi_process_mem_mb() takes ~100 ms; calling it per clip would add
        5 s overhead to a 50-clip benchmark for tiny
    """
    raw = sample["audio"]
    audio_bytes = raw.get("bytes") or open(raw["path"], "rb").read()
    audio_array, sr = sf.read(io.BytesIO(audio_bytes),
                               dtype="float32", always_2d=False)
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)
    reference   = sample["text"].lower().strip()
    audio_dur_s = len(audio_array) / sr

    torch.cuda.reset_peak_memory_stats(device)
    gpu_baseline = _gpu_alloc_mb(device)
    cpu_baseline = _cpu_rss_mb()

    _ps    = PowerSampler()
    _gpu_s = GPUSampler(device=device)
    _ps.start()
    _gpu_s.start()

    prediction, ttft_s, total_s, n_tokens = transcribe_fn(audio_array, sr)
    prediction = re.sub(r"[^\w\s]", "", prediction.lower().strip())

    energy_j, avg_power_w, power_source = _ps.stop()
    util_mean, util_median, _, torch_peak, gpu_source = _gpu_s.stop()

    # PyTorch-allocator peak (delta from baseline before this clip)
    gpu_peak_mb  = max(0.0, (torch.cuda.max_memory_allocated(device) / 1e6)
                        - gpu_baseline)
    cpu_delta_mb = max(0.0, _cpu_rss_mb() - cpu_baseline)

    acc = compute_accuracy(reference, prediction)
    return SampleMetrics(
        audio_duration_s=audio_dur_s,
        ttft_s=ttft_s,
        total_infer_s=total_s,
        transcription_rate=len(prediction) / max(audio_dur_s, 1e-9),
        tokens_per_sec=n_tokens / max(total_s, 1e-9),
        rtf=total_s / max(audio_dur_s, 1e-9),
        gpu_mem_peak_mb=gpu_peak_mb,
        cpu_mem_delta_mb=cpu_delta_mb,
        energy_j=energy_j,
        avg_power_w=avg_power_w,
        avg_voltage_v=0.0,             # no reliable voltage source exposed here
        joules_per_token=energy_j / max(n_tokens, 1),
        power_source=power_source,
        gpu_util_mean_pct=max(0.0, util_mean),
        gpu_util_median_pct=max(0.0, util_median),
        engine_mem_used_mb=engine_mem_mb,   # from _smi_process_mem_mb() at load time
        engine_mem_peak_mb=engine_mem_mb,
        gpu_source=gpu_source,
        reference=reference,
        prediction=prediction,
        **acc,
    )


# ── HuggingFace backend ───────────────────────────────────────────────────────

def _benchmark_hf(model_id: str, warmup: list,
                   dataset: list, device: torch.device) -> ModelResult:
    tag = model_id.split("/")[-1]
    print(f"\n{'='*64}\n  Model : {tag}\n{'='*64}")

    t0 = time.perf_counter()
    print("  Compiling (torch.compile) …")
    runner = WhisperHF(
        model_id=model_id,
        device=device,
        max_new_tokens=MAX_NEW_TOKENS,
        language=LANGUAGE,
        task=TASK,
    )
    print(f"  Loaded {time.perf_counter()-t0:.1f}s")

    mem_tracker = ProcessMemoryTracker(device)
    mem_tracker.start()

    # Initial reading after load; refresh again after warmup and early real clips.
    engine_mem_mb = mem_tracker.current_peak_mb()
    print(f"  Process GPU memory (initial): {engine_mem_mb:.0f} MB")

    print(f"  Warmup ({len(warmup)} clips) …")
    runner.warmup(warmup)
    engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
    print(f"  Process GPU memory (post-warmup): {engine_mem_mb:.0f} MB")

    result = ModelResult(model_id=model_id)
    print(f"  Running {len(dataset)} clips …")
    for i, sample in enumerate(dataset):
        sm = _run_clip(sample, runner.transcribe, device, engine_mem_mb)
        if i < 3:
            engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
            sm.engine_mem_used_mb = engine_mem_mb
            sm.engine_mem_peak_mb = engine_mem_mb
        result.samples.append(sm)
        if i < 3:
            _print_clip_brief(i, sm)

    engine_mem_mb = max(engine_mem_mb, mem_tracker.stop())
    for sm in result.samples:
        sm.engine_mem_peak_mb = max(sm.engine_mem_peak_mb, engine_mem_mb)
        sm.engine_mem_used_mb = max(sm.engine_mem_used_mb, engine_mem_mb)

    del runner; gc.collect(); torch.cuda.empty_cache()
    _print_aggregate(result)
    return result
# ── TensorRT backend ──────────────────────────────────────────────────────────

def _benchmark_trt(tag: str, model_id: str, warmup: list,
                    dataset: list, device: torch.device) -> ModelResult:
    print(f"\n{'='*64}\n  Model : {tag}  [TRT fp16]\n{'='*64}")

    eng_dir = TRT_ENGINES_DIR / tag
    if not eng_dir.exists():
        raise FileNotFoundError(
            f"TRT engines not found at {eng_dir}\n"
            f"Run: make whisper WHISPER_MODELS=\"{tag}\"")

    t0 = time.perf_counter()
    runner = WhisperTRTBenchmark(
        model_id=model_id,
        engine_dir=eng_dir,
        device=device,
        max_new_tokens=MAX_NEW_TOKENS,
        language=LANGUAGE,
        task=TASK,
    )
    print(f"  Loaded {time.perf_counter()-t0:.1f}s")

    mem_tracker = ProcessMemoryTracker(device)
    mem_tracker.start()

    # Initial reading after engine load; refresh again after warmup and early clips.
    # TRT uses cudaMalloc directly, so nvidia-smi remains the main source.
    engine_mem_mb = mem_tracker.current_peak_mb()
    print(f"  Process GPU memory (initial): {engine_mem_mb:.0f} MB")

    print(f"  Warmup ({len(warmup)} clips) …")
    runner.warmup(warmup)
    engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
    print(f"  Process GPU memory (post-warmup): {engine_mem_mb:.0f} MB")

    result = ModelResult(model_id=model_id + ' [TRT]')
    print(f"  Running {len(dataset)} clips …")
    for i, sample in enumerate(dataset):
        sm = _run_clip(sample, runner.transcribe, device, engine_mem_mb)
        if i < 3:
            engine_mem_mb = max(engine_mem_mb, mem_tracker.current_peak_mb())
            sm.engine_mem_used_mb = engine_mem_mb
            sm.engine_mem_peak_mb = engine_mem_mb
        result.samples.append(sm)
        if i < 3:
            _print_clip_brief(i, sm)

    engine_mem_mb = max(engine_mem_mb, mem_tracker.stop())
    for sm in result.samples:
        sm.engine_mem_peak_mb = max(sm.engine_mem_peak_mb, engine_mem_mb)
        sm.engine_mem_used_mb = max(sm.engine_mem_used_mb, engine_mem_mb)

    del runner; gc.collect(); torch.cuda.empty_cache()

    _print_aggregate(result)
    return result
# ── Print helpers ─────────────────────────────────────────────────────────────

def _print_clip_brief(i: int, sm: SampleMetrics):
    util_str = (f"{sm.gpu_util_median_pct:.1f}%"
                if sm.gpu_util_median_pct > 0 else "n/a (<10ms window)")
    print(f"\n  clip {i+1}: {sm.reference[:65]}")
    print(f"           {sm.prediction[:65]}")
    print(f"           dur={sm.audio_duration_s:.2f}s  "
          f"TTFT={sm.ttft_s*1000:.0f}ms  total={sm.total_infer_s*1000:.0f}ms  "
          f"RTF={sm.rtf:.3f}")
    print(f"           WER={sm.wer*100:.1f}%  BLEU={sm.bleu:.3f}  "
          f"util={util_str}  "
          f"eng={sm.engine_mem_used_mb:.0f}MB  "
          f"{sm.avg_power_w:.1f}W  {sm.energy_j:.3f}J")


def _print_aggregate(result: ModelResult):
    s = result.summary()
    t, m, a, g, e = s["timing"], s["memory"], s["accuracy"], s["gpu"], s["energy"]
    print(f"\n  Aggregate ────────────────────────────────────────────")
    print(f"  TTFT              {t['ttft_ms_mean']:>8.1f} ms ± {t['ttft_ms_std']:.1f}")
    print(f"  Total infer       {t['total_infer_ms_mean']:>8.1f} ms")
    print(f"  RTF               {t['rtf_mean']:>8.4f}")
    print(f"  Tokens/s          {t['tokens_per_sec_mean']:>8.1f}")
    print(f"  GPU peak MB mean  {m['gpu_peak_mb_mean']:>8.1f}  (torch allocator delta)")
    print(f"  Engine mem        {m['engine_mem_used_mb_mean']:>8.0f} MB  (nvidia-smi proc, static)")
    print(f"  GPU util mean     {g['util_mean_pct']:>8.2f}%  "
          f"median {g['util_median_pct']:.2f}%  ({g['util_source']})")
    print(f"  WER               {a['wer_pct']:>8.3f}%")
    print(f"  BLEU              {a['bleu']:>8.4f}")
    print(f"  Power mean        {e['avg_power_w_mean']:>8.2f} W  ({e['power_source']})")
    print(f"  Energy/clip       {e['energy_j_mean']:>8.4f} J")
    print(f"  Energy total      {e['energy_j_total']:>8.4f} J")
    print(f"  Joules/token      {e['joules_per_token']:>8.6f}")


# ── Comparison table ──────────────────────────────────────────────────────────

def print_comparison(results: List[ModelResult]):
    sums  = [r.summary() for r in results]
    names = [s["model"].split("/")[-1] for s in sums]
    COL   = max(16, max(len(n) for n in names) + 2)

    def row(label, vals, fmt=".2f"):
        print(f"  {label:<30}" + "".join(format(v, fmt).rjust(COL) for v in vals))

    W      = 32 + COL * len(names)
    header = "".join(n.rjust(COL) for n in names)
    div    = "─" * W

    print(f"\n{'='*W}\n  FULL COMPARISON\n{'='*W}")
    print(f"  {'':30}{header}")
    print(div)

    print("  ── Timing ──────────────────────────────────────────────")
    row("TTFT (ms)",              [s["timing"]["ttft_ms_mean"]           for s in sums])
    row("Total infer (ms)",       [s["timing"]["total_infer_ms_mean"]    for s in sums])
    row("RTF",                    [s["timing"]["rtf_mean"]               for s in sums], ".4f")
    row("Transcription rate c/s", [s["timing"]["transcription_rate_cps"] for s in sums], ".1f")
    row("Tokens/s",               [s["timing"]["tokens_per_sec_mean"]    for s in sums], ".1f")

    print("  ── Energy ──────────────────────────────────────────────")
    row("Energy/clip J",          [s["energy"]["energy_j_mean"]      for s in sums], ".4f")
    row("Avg power W",            [s["energy"]["avg_power_w_mean"]   for s in sums], ".3f")
    row("Joules/token",           [s["energy"]["joules_per_token"]   for s in sums], ".6f")

    print("  ── Memory ──────────────────────────────────────────────")
    row("GPU peak MB mean",       [s["memory"]["gpu_peak_mb_mean"]         for s in sums], ".1f")
    row("GPU peak MB max",        [s["memory"]["gpu_peak_mb_max"]          for s in sums], ".1f")
    row("Engine mem MB",          [s["memory"]["engine_mem_used_mb_mean"]  for s in sums], ".0f")

    print("  ── GPU Utilization (nvmlDeviceGetUtilizationRates) ─────")
    row("GPU util mean (%)",      [s["gpu"]["util_mean_pct"]   for s in sums], ".2f")
    row("GPU util median (%)",    [s["gpu"]["util_median_pct"] for s in sums], ".2f")
    print(f"  {'':30}  source: {sums[0]['gpu']['util_source'] if sums else 'n/a'}")

    print("  ── Accuracy ────────────────────────────────────────────")
    row("WER (%)",                [s["accuracy"]["wer_pct"]           for s in sums])
    row("FuzzyWuzzy ratio",       [s["accuracy"]["fuzzy_ratio"]        for s in sums])
    row("FuzzyWuzzy partial",     [s["accuracy"]["fuzzy_partial"]      for s in sums])
    row("Levenshtein (norm)",     [s["accuracy"]["levenshtein_norm"]   for s in sums], ".4f")
    row("Cosine similarity",      [s["accuracy"]["cosine_similarity"]  for s in sums], ".4f")
    row("BLEU",                   [s["accuracy"]["bleu"]               for s in sums], ".4f")
    print(div)


# ── Persist results ───────────────────────────────────────────────────────────

def save_results(results: List[ModelResult], path="whisper_results.json"):
    with open(path, "w") as f:
        json.dump({"summaries": [r.summary() for r in results]}, f, indent=2)
    print(f"\n[Saved] {path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models", nargs="+", default=None,
        help=f"Whisper sizes to benchmark (default: all in settings: {list(MODELS)})",
    )
    ap.add_argument("--n", type=int, default=NUM_SAMPLES,
                    help=f"Number of clips per model (default: {NUM_SAMPLES})")
    ap.add_argument("--no-trt", action="store_true", help="Skip TRT backend")
    ap.add_argument("--no-hf",  action="store_true", help="Skip HF backend")
    args = ap.parse_args()

    requested = args.models or list(MODELS)
    unknown = [t for t in requested if t not in MODELS]
    if unknown:
        ap.error(f"unknown whisper tag(s): {unknown}. Known: {list(MODELS)}")

    print("Whisper Single-Batch Jetson Benchmark")
    print(f"PyTorch {torch.__version__}  |  CUDA {torch.version.cuda}")
    print_environment_checks()

    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA unavailable.")
    device = torch.device("cuda")
    props  = torch.cuda.get_device_properties(0)
    print(f"\nGPU : {props.name}  |  VRAM {props.total_memory/1e9:.1f} GB\n")

    print(f"[Dataset] {DATASET_PRESET}  →  "
          f"{DATASET_NAME} / {DATASET_SUBSET} / {DATASET_SPLIT}")
    ds_stream = load_dataset(DATASET_NAME, DATASET_SUBSET,
                              split=DATASET_SPLIT, streaming=True)
    ds_stream = ds_stream.cast_column("audio", Audio(decode=False))

    WARMUP   = 5
    n_total  = (args.n if args.n is not None else 9_999_999) + WARMUP
    all_s    = list(itertools.islice(ds_stream, n_total))
    warmup_s = all_s[:WARMUP]
    samples  = all_s[WARMUP:]
    print(f"[Dataset] {WARMUP} warmup + {len(samples)} benchmark clips\n")

    run_trt = USE_TRT and not args.no_trt
    run_hf  = not args.no_hf

    results: List[ModelResult] = []
    for tag in requested:
        model_id = MODELS[tag]
        if run_trt:
            try:
                results.append(_benchmark_trt(tag, model_id, warmup_s, samples, device))
            except Exception as e:
                print(f"\n[Warning] TRT failed for {tag}: {e}")
        if run_hf:
            results.append(_benchmark_hf(model_id, warmup_s, samples, device))

    print_comparison(results)
    save_results(results)


if __name__ == "__main__":
    main()
