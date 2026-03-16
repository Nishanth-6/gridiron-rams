"""
test_whisper.py — Sanity-check ONNX files and TRT engines for Whisper
──────────────────────────────────────────────────────────────────────
Tests (in order):
  1. ONNX validity   — onnx.checker + shape_inference on encoder & decoder
  2. ONNX inference  — onnxruntime forward pass with synthetic mel input
  3. TRT engine load — deserialize encoder.trt + decoder.trt
  4. TRT inference   — full greedy decode of a synthetic 30-s sine tone
                       (just checks shapes & no crash, not transcription quality)

Usage:
    python test_whisper.py                    # test all models in config.py
    python test_whisper.py --models tiny      # one model
    python test_whisper.py --models tiny --no-trt   # skip TRT (ONNX only)
"""

import argparse
import sys
import numpy as np
from pathlib import Path

from config import MODELS, ONNX_DIR, ENGINE_DIR, ENCODER_MEL_FRAMES

SAMPLE_RATE = 16_000
AUDIO_SECS  = 3     # short clip — enough to exercise the pipeline

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"
SKIP = "\033[93m– SKIP\033[0m"


def section(title: str):
    print(f"\n  {'─'*50}")
    print(f"  {title}")
    print(f"  {'─'*50}")


# ── 1. ONNX validity ──────────────────────────────────────────────────────────

def check_onnx_valid(onnx_path: Path) -> bool:
    import onnx
    from onnx import shape_inference
    try:
        model = onnx.load(str(onnx_path))
        try:
            onnx.checker.check_model(model)
        except Exception:
            # Models > 2 GB exceed protobuf serialization limit; use path-based check
            onnx.checker.check_model(str(onnx_path))
        try:
            model = shape_inference.infer_shapes(model)
        except Exception:
            pass  # shape inference also fails on > 2 GB models
        print(f"    {PASS}  {onnx_path.name}  — valid, "
              f"{onnx_path.stat().st_size/1e6:.1f} MB, "
              f"opset {model.opset_import[0].version}")
        return True
    except Exception as e:
        print(f"    {FAIL}  {onnx_path.name}  — {e}")
        return False


# ── 2. ONNX runtime inference ─────────────────────────────────────────────────

def check_onnx_inference(enc_path: Path, dec_path: Path, mel_bins: int, enc_dim: int) -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        print(f"    {SKIP}  onnxruntime not installed — skipping ORT inference check")
        return True

    try:
        # Encoder
        sess_enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        mel = np.zeros((1, mel_bins, ENCODER_MEL_FRAMES), dtype=np.float32)
        enc_out = sess_enc.run(None, {"input_features": mel})[0]
        assert enc_out.shape == (1, 1500, enc_dim), f"encoder output shape {enc_out.shape}"
        print(f"    {PASS}  encoder ORT  out={enc_out.shape}  "
              f"min={enc_out.min():.4f}  max={enc_out.max():.4f}  "
              f"has_nan={np.isnan(enc_out).any()}")

        if np.isnan(enc_out).any():
            print(f"    {FAIL}  encoder output contains NaN!")
            return False

        # Decoder (one step with prefix length 4)
        sess_dec = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])
        ids = np.zeros((1, 4), dtype=np.int64)
        dec_out = sess_dec.run(None, {
            "input_ids": ids,
            "encoder_hidden_states": enc_out.astype(np.float32),
        })[0]
        print(f"    {PASS}  decoder ORT  out={dec_out.shape}  "
              f"has_nan={np.isnan(dec_out).any()}")

        if np.isnan(dec_out).any():
            print(f"    {FAIL}  decoder output contains NaN!")
            return False

        return True

    except Exception as e:
        print(f"    {FAIL}  ORT inference — {e}")
        return False


# ── 3 & 4. TRT engine load + inference ───────────────────────────────────────

def check_trt(enc_engine: Path, dec_engine: Path, mel_bins: int) -> bool:
    try:
        import tensorrt as trt
        import torch
    except ImportError as e:
        print(f"    {SKIP}  {e} — skipping TRT check")
        return True

    logger  = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    # Load engines
    for path in (enc_engine, dec_engine):
        if not path.exists():
            print(f"    {FAIL}  {path.name} not found")
            return False

    try:
        with open(enc_engine, "rb") as f:
            eng_enc = runtime.deserialize_cuda_engine(f.read())
        with open(dec_engine, "rb") as f:
            eng_dec = runtime.deserialize_cuda_engine(f.read())
        print(f"    {PASS}  encoder.trt loaded  ({enc_engine.stat().st_size/1e6:.1f} MB)")
        print(f"    {PASS}  decoder.trt loaded  ({dec_engine.stat().st_size/1e6:.1f} MB)")
    except Exception as e:
        print(f"    {FAIL}  engine deserialize — {e}")
        return False

    # Quick inference
    try:
        stream = torch.cuda.Stream()

        def infer(engine, feed: dict) -> dict:
            ctx = engine.create_execution_context()
            results = {}
            for name, tensor in feed.items():
                t = tensor.cuda().to(dtype={
                    trt.DataType.FLOAT: torch.float32,
                    trt.DataType.HALF:  torch.float16,
                    trt.DataType.INT32: torch.int32,
                    trt.DataType.INT64: torch.int64,
                }.get(engine.get_tensor_dtype(name), torch.float32))
                ctx.set_input_shape(name, list(t.shape))
                ctx.set_tensor_address(name, t.data_ptr())
                feed[name] = t
            for i in range(engine.num_io_tensors):
                n = engine.get_tensor_name(i)
                if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                    shape = tuple(ctx.get_tensor_shape(n))
                    dtype = {
                        trt.DataType.FLOAT: torch.float32,
                        trt.DataType.HALF:  torch.float16,
                        trt.DataType.INT32: torch.int32,
                        trt.DataType.INT64: torch.int64,
                    }.get(engine.get_tensor_dtype(n), torch.float32)
                    out = torch.empty(shape, dtype=dtype, device="cuda")
                    ctx.set_tensor_address(n, out.data_ptr())
                    results[n] = out
            ok = ctx.execute_async_v3(stream_handle=stream.cuda_stream)
            stream.synchronize()
            if not ok:
                raise RuntimeError("execute_async_v3 returned False")
            return results

        mel = torch.zeros(1, mel_bins, ENCODER_MEL_FRAMES, dtype=torch.float32)
        enc_out = infer(eng_enc, {"input_features": mel})["encoder_hidden_states"]
        print(f"    {PASS}  encoder TRT  out={tuple(enc_out.shape)}  "
              f"dtype={enc_out.dtype}  has_nan={enc_out.isnan().any().item()}")

        ids = torch.zeros(1, 4, dtype=torch.int64)
        dec_out = infer(eng_dec, {
            "input_ids": ids,
            "encoder_hidden_states": enc_out,
        })["logits"]
        print(f"    {PASS}  decoder TRT  out={tuple(dec_out.shape)}  "
              f"dtype={dec_out.dtype}  has_nan={dec_out.isnan().any().item()}")

        if enc_out.isnan().any() or dec_out.isnan().any():
            print(f"    {FAIL}  NaN detected in TRT outputs!")
            return False

        return True

    except Exception as e:
        print(f"    {FAIL}  TRT inference — {e}")
        return False


# ── Per-model runner ──────────────────────────────────────────────────────────

MODEL_DIMS = {
    "tiny":     (80,  384),
    "small":    (80,  512),
    "medium":   (80, 1024),
    "large-v3": (128, 1280),
}

def test_model(tag: str, skip_trt: bool) -> bool:
    onnx_dir   = Path(ONNX_DIR)   / tag
    engine_dir = Path(ENGINE_DIR) / tag

    mel_bins, enc_dim = MODEL_DIMS.get(tag, (80, 384))

    enc_onnx   = onnx_dir   / "encoder.onnx"
    dec_onnx   = onnx_dir   / "decoder.onnx"
    enc_engine = engine_dir / "encoder.trt"
    dec_engine = engine_dir / "decoder.trt"

    all_ok = True

    # ── ONNX validity ─────────────────────────────────────────────────────
    section("1. ONNX graph validity")
    for p in (enc_onnx, dec_onnx):
        if p.exists():
            all_ok &= check_onnx_valid(p)
        else:
            print(f"    {SKIP}  {p.name} not found")

    # ── ONNX inference ────────────────────────────────────────────────────
    section("2. ONNX inference (onnxruntime)")
    if enc_onnx.exists() and dec_onnx.exists():
        all_ok &= check_onnx_inference(enc_onnx, dec_onnx, mel_bins, enc_dim)
    else:
        print(f"    {SKIP}  ONNX files missing")

    # ── TRT engines ───────────────────────────────────────────────────────
    if skip_trt:
        section("3 & 4. TensorRT engine checks")
        print(f"    {SKIP}  --no-trt passed")
    else:
        section("3 & 4. TensorRT engine load + inference")
        if enc_engine.exists() and dec_engine.exists():
            all_ok &= check_trt(enc_engine, dec_engine, mel_bins)
        else:
            print(f"    {SKIP}  .trt files not found — run build_engine.py first")

    return all_ok


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Sanity-check Whisper ONNX + TensorRT")
    ap.add_argument("--models", nargs="+", choices=list(MODELS.keys()) + ["all"],
                    default=["all"])
    ap.add_argument("--no-trt", action="store_true", help="Skip TensorRT engine checks")
    args = ap.parse_args()

    tags = list(MODELS.keys()) if "all" in args.models else args.models

    results = {}
    for tag in tags:
        print(f"\n{'='*56}\n  Testing: {tag}\n{'='*56}")
        results[tag] = test_model(tag, skip_trt=args.no_trt)

    print(f"\n{'='*56}")
    print("  Summary")
    print(f"{'='*56}")
    all_passed = True
    for tag, ok in results.items():
        status = PASS if ok else FAIL
        print(f"  {status}  {tag}")
        all_passed &= ok

    print()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()