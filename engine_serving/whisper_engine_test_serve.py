"""
whisper_engine_test_serve.py
============================
Test client for the Whisper TRT OpenAI-compatible server.

Requires server to be running first, for example:
    python whisper_engine_serve.py --engine large-v3 --port 8030

Usage:
    python whisper_engine_test_serve.py --audio /path/to/sample.wav
    python whisper_engine_test_serve.py --dir ../audio_processing/sample_audio --quick 10
    python whisper_engine_test_serve.py --dataset-preset librispeech_clean_test --dataset-samples 20
    python whisper_engine_test_serve.py --manifest whisper_test_manifest.json
    python whisper_engine_test_serve.py --interactive
"""

import argparse
import importlib.util
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests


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

DEFAULT_URL = f"http://localhost:{SHARED_CONFIG.WHISPER_SERVER_PORT}"
DEFAULT_MODEL = f"whisper-trt-{SHARED_CONFIG.DEFAULT_WHISPER_ENGINE_NAME}"
SUPPORTED_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}

# Match whisper_jetson_benchmark.py dataset presets.
DEFAULT_DATASET_PRESET = "librispeech_clean_test"
_DEFAULT_DATASET_SAMPLES = 10
_PRESETS = {
    "librispeech_clean_test": dict(name="openslr/librispeech_asr", subset="clean", split="test"),
    "librispeech_other_test": dict(name="openslr/librispeech_asr", subset="other", split="test"),
    "librispeech_clean_train": dict(name="openslr/librispeech_asr", subset="clean", split="train.100"),
    "tedlium": dict(name="LIUM/tedlium", subset="release3", split="test"),
    "mls_english": dict(name="facebook/multilingual_librispeech", subset="english", split="test"),
    "esb_diagnostic": dict(name="esb/diagnostic-dataset", subset="librispeech", split="test"),
    "gigaspeech_xs": dict(name="speechcolab/gigaspeech", subset="xs", split="validation"),
    "common_voice": dict(name="mozilla-foundation/common_voice_17_0", subset="en", split="test"),
}


@dataclass
class AudioCase:
    file_path: Optional[Path] = None
    audio_bytes: Optional[bytes] = None
    file_name: str = "sample.wav"
    expected_contains: Optional[str] = None
    note: str = ""
    reference: str = ""

    def source_label(self) -> str:
        if self.file_path is not None:
            return str(self.file_path)
        return self.file_name


def check_health(base_url: str) -> str:
    try:
        resp = requests.get(f"{base_url}/v1/models", timeout=5)
        resp.raise_for_status()
        models = [m.get("id", "") for m in resp.json().get("data", [])]
        if not models:
            raise RuntimeError("No models returned by /v1/models")
        print(f"[serve] Online @ {base_url} - models: {models}")
        return models[0]
    except Exception as ex:
        print(f"[ERROR] Server not reachable at {base_url}: {ex}")
        print("        Start it with: python whisper_engine_serve.py --engine large-v3 --port 8030")
        raise SystemExit(1)


def _transcribe_bytes(
    base_url: str,
    model: str,
    file_name: str,
    audio_bytes: bytes,
    response_format: str = "json",
    timeout_s: int = 120,
) -> tuple[str, float, int]:
    t0 = time.perf_counter()

    files = {
        "file": (file_name, audio_bytes, "application/octet-stream"),
    }
    data = {
        "model": model,
        "response_format": response_format,
    }
    resp = requests.post(
        f"{base_url}/v1/audio/transcriptions",
        files=files,
        data=data,
        timeout=timeout_s,
    )

    roundtrip_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()

    if response_format == "text":
        return resp.text.strip(), roundtrip_ms, -1

    payload = resp.json()
    text = payload.get("text", "").strip()
    server_ms = float(payload.get("x_latency_ms", roundtrip_ms))
    n_tokens = int(payload.get("x_output_tokens", -1))
    return text, server_ms, n_tokens


def transcribe_file(
    base_url: str,
    model: str,
    file_path: Path,
    response_format: str = "json",
    timeout_s: int = 120,
) -> tuple[str, float, int]:
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    audio_bytes = file_path.read_bytes()
    return _transcribe_bytes(
        base_url=base_url,
        model=model,
        file_name=file_path.name,
        audio_bytes=audio_bytes,
        response_format=response_format,
        timeout_s=timeout_s,
    )


def run_case(base_url: str, model: str, case: AudioCase, response_format: str):
    label = case.note or case.source_label()
    try:
        if case.audio_bytes is not None:
            text, latency_ms, n_tokens = _transcribe_bytes(
                base_url=base_url,
                model=model,
                file_name=case.file_name,
                audio_bytes=case.audio_bytes,
                response_format=response_format,
            )
        elif case.file_path is not None:
            text, latency_ms, n_tokens = transcribe_file(
                base_url=base_url,
                model=model,
                file_path=case.file_path,
                response_format=response_format,
            )
        else:
            raise ValueError("AudioCase has neither file_path nor audio_bytes")
    except requests.HTTPError as ex:
        body = ex.response.text[:250] if ex.response is not None else str(ex)
        print(f"\n❌ [{label}]")
        print(f"   File   : {case.source_label()}")
        print(f"   HTTP   : {body}")
        return False, 0.0, 0
    except Exception as ex:
        print(f"\n❌ [{label}]")
        print(f"   File   : {case.source_label()}")
        print(f"   Error  : {ex}")
        return False, 0.0, 0

    ok = True
    if case.expected_contains:
        ok = case.expected_contains.lower() in text.lower()

    print(f"\n{'✅' if ok else '❌'} [{label}]")
    print(f"   File   : {case.source_label()}")
    print(f"   Text   : {text}")
    print(f"   Latency: {latency_ms:.0f} ms")
    if n_tokens >= 0:
        print(f"   Tokens : {n_tokens}")
    if case.reference:
        print(f"   Ref    : {case.reference[:120]}")
    if case.expected_contains:
        print(f"   Expect : contains '{case.expected_contains}'")

    return ok, latency_ms, max(0, n_tokens)


def discover_audio_files(folder: Path, recursive: bool) -> list[Path]:
    if not folder.exists():
        return []

    pattern = "**/*" if recursive else "*"
    files = [
        p for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]
    return sorted(files)


def load_manifest(path: Path) -> list[AudioCase]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = []
    for item in data:
        fp = Path(item["file"])
        expected = item.get("expected_contains")
        note = item.get("note", "")
        cases.append(AudioCase(file_path=fp, expected_contains=expected, note=note))
    return cases


def load_dataset_cases(dataset_preset: str, num_samples: int) -> list[AudioCase]:
    if dataset_preset not in _PRESETS:
        valid = ", ".join(sorted(_PRESETS.keys()))
        raise ValueError(f"Unknown dataset preset '{dataset_preset}'. Valid presets: {valid}")

    if num_samples <= 0:
        raise ValueError("num_samples must be > 0")

    try:
        from datasets import Audio, load_dataset
    except Exception as ex:
        raise RuntimeError(
            "datasets package not available. Install with: pip install datasets"
        ) from ex

    cfg = _PRESETS[dataset_preset]
    print(
        f"[dataset] Loading {dataset_preset}: "
        f"{cfg['name']} / {cfg['subset']} / {cfg['split']} (streaming)"
    )

    ds_stream = load_dataset(
        cfg["name"],
        cfg["subset"],
        split=cfg["split"],
        streaming=True,
    )
    ds_stream = ds_stream.cast_column("audio", Audio(decode=False))

    cases: list[AudioCase] = []
    for idx, sample in enumerate(itertools.islice(ds_stream, num_samples)):
        raw = sample.get("audio", {})
        audio_bytes = raw.get("bytes")
        path = raw.get("path")

        if audio_bytes is None and path:
            p = Path(path)
            if p.exists():
                audio_bytes = p.read_bytes()

        if audio_bytes is None:
            continue

        file_name = Path(path).name if path else f"{dataset_preset}_{idx+1}.flac"
        reference = str(sample.get("text", "")).strip()
        cases.append(
            AudioCase(
                audio_bytes=audio_bytes,
                file_name=file_name,
                note=f"hf:{dataset_preset}:{idx+1}",
                reference=reference,
            )
        )

    return cases


def run_batch(base_url: str, model: str, cases: list[AudioCase], response_format: str):
    print("=" * 72)
    print(f"  Whisper Server Batch Test - {len(cases)} files")
    print(f"  Server: {base_url}")
    print(f"  Model : {model}")
    print("=" * 72)

    passed = 0
    total_ms = 0.0
    total_tokens = 0

    for case in cases:
        ok, ms, toks = run_case(base_url, model, case, response_format)
        total_ms += ms
        total_tokens += toks
        if ok:
            passed += 1

    n = max(1, len(cases))
    print("\n" + "=" * 72)
    print(f"  RESULT : {passed}/{len(cases)} passed")
    print(f"  Avg lat: {total_ms / n:.0f} ms")
    if total_tokens > 0:
        print(f"  Avg tok: {total_tokens / n:.1f}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser(description="Test client for whisper_engine_serve.py")
    ap.add_argument("--url", default=DEFAULT_URL, help="Server base URL")
    ap.add_argument("--model", default=None, help="Model id to send in request; defaults to served model")

    ap.add_argument("--audio", default=None, help="Single audio file path")
    ap.add_argument("--dir", default=None, help="Directory with audio files")
    ap.add_argument("--recursive", action="store_true", help="Recursively scan --dir")
    ap.add_argument("--quick", type=int, default=0, help="Only run first N files")

    ap.add_argument("--dataset-preset", default=DEFAULT_DATASET_PRESET, choices=sorted(_PRESETS.keys()))
    ap.add_argument("--dataset-samples", type=int, default=_DEFAULT_DATASET_SAMPLES)

    ap.add_argument("--manifest", default=None, help="JSON manifest: [{file, expected_contains?, note?}, ...]")
    ap.add_argument("--interactive", action="store_true", help="Interactive file-path REPL")
    ap.add_argument("--response-format", default="json", choices=["json", "text"])

    args = ap.parse_args()

    served_model = check_health(args.url)
    model = args.model or served_model or DEFAULT_MODEL

    if args.audio:
        case = AudioCase(file_path=Path(args.audio), note="single")
        run_case(args.url, model, case, args.response_format)
        return

    if args.manifest:
        cases = load_manifest(Path(args.manifest))
        if not cases:
            print("[ERROR] Manifest is empty")
            raise SystemExit(1)
        run_batch(args.url, model, cases, args.response_format)
        return

    if args.interactive:
        print("Interactive mode. Paste an audio file path, Ctrl+C to exit.\n")
        while True:
            try:
                raw = input("> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nbye")
                return

            if not raw:
                continue

            run_case(
                base_url=args.url,
                model=model,
                case=AudioCase(file_path=Path(raw), note="interactive"),
                response_format=args.response_format,
            )

    if args.dir:
        folder = Path(args.dir)
        files = discover_audio_files(folder, args.recursive)
        if not files:
            print(f"[ERROR] No audio files found in {folder}")
            print("        Use --audio /path/file.wav or --dataset-samples N")
            raise SystemExit(1)
        if args.quick > 0:
            files = files[: args.quick]
        cases = [AudioCase(file_path=f, note=f.name) for f in files]
        run_batch(args.url, model, cases, args.response_format)
        return

    # Default batch source: same dataset path as whisper_jetson_benchmark.py
    sample_count = args.quick if args.quick > 0 else args.dataset_samples
    cases = load_dataset_cases(args.dataset_preset, sample_count)
    if not cases:
        print("[ERROR] Dataset yielded no audio payloads")
        raise SystemExit(1)
    run_batch(args.url, model, cases, args.response_format)


if __name__ == "__main__":
    main()
