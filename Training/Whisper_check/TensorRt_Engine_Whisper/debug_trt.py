"""
debug_trt.py — Compare HF vs TRT outputs step by step
──────────────────────────────────────────────────────
Runs a real audio clip through both the HuggingFace model and the TRT
engines, printing intermediate values at each stage to pinpoint where
the divergence occurs.

Usage:
    python debug_trt.py --models tiny
"""

import argparse
import io
import numpy as np
import torch
from pathlib import Path
from datasets import load_dataset, Audio
import soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from config import MODELS, ENGINE_DIR

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m!\033[0m"


def load_audio_sample() -> tuple:
    """Grab one real clip from librispeech."""
    print("  Loading one real audio sample from librispeech …")
    ds = load_dataset("openslr/librispeech_asr", "clean", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    sample = next(iter(ds))
    raw = sample["audio"]
    audio_bytes = raw.get("bytes") or open(raw["path"], "rb").read()
    audio_array, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)
    reference = sample["text"].lower().strip()
    print(f"  Loaded {len(audio_array)/sr:.2f}s clip")
    print(f"  REF: {reference[:80]}")
    return audio_array, sr, reference


def check_encoder(processor, audio_array, sr, engine_dir: Path, device):
    print("\n── Encoder comparison ───────────────────────────────────────")

    # HF encoder
    model_id = f"openai/whisper-{engine_dir.name}"
    hf_model = WhisperForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).to(device)
    hf_model.eval()

    feats = processor(audio_array, sampling_rate=sr, return_tensors="pt").input_features.to(device)
    with torch.no_grad():
        hf_enc = hf_model.model.encoder(feats).last_hidden_state  # (1,1500,d)

    print(f"  HF encoder out  shape={tuple(hf_enc.shape)}  "
          f"min={hf_enc.min():.4f}  max={hf_enc.max():.4f}  "
          f"mean={hf_enc.mean():.4f}  std={hf_enc.std():.4f}")

    # TRT encoder
    import tensorrt as trt_mod
    logger  = trt_mod.Logger(trt_mod.Logger.WARNING)
    runtime = trt_mod.Runtime(logger)
    stream  = torch.cuda.Stream()

    with open(engine_dir / "encoder.trt", "rb") as f:
        eng = runtime.deserialize_cuda_engine(f.read())
    ctx = eng.create_execution_context()

    feats_cuda = feats.to(device, dtype=torch.float32)
    ctx.set_input_shape("input_features", list(feats_cuda.shape))
    ctx.set_tensor_address("input_features", feats_cuda.data_ptr())

    enc_shape = tuple(ctx.get_tensor_shape("encoder_hidden_states"))
    trt_enc   = torch.empty(enc_shape, dtype=torch.float32, device=device)
    ctx.set_tensor_address("encoder_hidden_states", trt_enc.data_ptr())
    ctx.execute_async_v3(stream_handle=stream.cuda_stream)
    stream.synchronize()

    print(f"  TRT encoder out shape={tuple(trt_enc.shape)}  "
          f"min={trt_enc.min():.4f}  max={trt_enc.max():.4f}  "
          f"mean={trt_enc.mean():.4f}  std={trt_enc.std():.4f}")

    diff = (hf_enc - trt_enc).abs()
    print(f"  |HF - TRT|       max={diff.max():.6f}  mean={diff.mean():.6f}")

    ok = diff.max().item() < 0.1
    print(f"  Encoder {'MATCH  ' if ok else 'MISMATCH'} {PASS if ok else FAIL}")

    del hf_model
    torch.cuda.empty_cache()
    return trt_enc, hf_enc


def check_decoder_step1(processor, trt_enc, hf_enc, engine_dir: Path, device):
    print("\n── Decoder step 1 comparison (prefix only) ─────────────────")

    model_id = f"openai/whisper-{engine_dir.name}"
    hf_model = WhisperForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).to(device)
    hf_model.eval()

    forced   = processor.get_decoder_prompt_ids(language="english", task="transcribe")
    prefix   = [processor.tokenizer.bos_token_id] + [t for _, t in forced]
    print(f"  Prefix tokens: {prefix}")

    ids_t = torch.tensor([prefix], dtype=torch.long, device=device)

    # HF decoder step
    with torch.no_grad():
        hf_out = hf_model.model.decoder(
            input_ids=ids_t,
            encoder_hidden_states=hf_enc.to(device),
            use_cache=False,
        )
        hf_logits = hf_model.proj_out(hf_out.last_hidden_state)  # (1, seq, vocab)

    hf_next = int(hf_logits[0, -1].argmax())
    hf_top5 = hf_logits[0, -1].topk(5)
    print(f"  HF  logits[-1]  min={hf_logits[0,-1].min():.3f}  "
          f"max={hf_logits[0,-1].max():.3f}  "
          f"argmax={hf_next} ({processor.tokenizer.decode([hf_next])!r})")
    print(f"  HF  top-5 tokens: "
          + " ".join(f"{processor.tokenizer.decode([i])!r}({v:.2f})"
                     for v, i in zip(hf_top5.values.tolist(), hf_top5.indices.tolist())))

    # TRT decoder step
    import tensorrt as trt_mod
    logger  = trt_mod.Logger(trt_mod.Logger.WARNING)
    runtime = trt_mod.Runtime(logger)
    stream  = torch.cuda.Stream()

    with open(engine_dir / "decoder.trt", "rb") as f:
        eng = runtime.deserialize_cuda_engine(f.read())
    ctx = eng.create_execution_context()

    ids_cuda = ids_t.to(device)
    enc_cuda = trt_enc.to(device, dtype=torch.float32)

    ctx.set_input_shape("input_ids", list(ids_cuda.shape))
    ctx.set_tensor_address("input_ids", ids_cuda.data_ptr())
    ctx.set_tensor_address("encoder_hidden_states", enc_cuda.data_ptr())

    logits_shape = tuple(ctx.get_tensor_shape("logits"))
    trt_logits   = torch.empty(logits_shape, dtype=torch.float32, device=device)
    ctx.set_tensor_address("logits", trt_logits.data_ptr())
    ctx.execute_async_v3(stream_handle=stream.cuda_stream)
    stream.synchronize()

    trt_next = int(trt_logits[0, -1].argmax())
    trt_top5 = trt_logits[0, -1].topk(5)
    print(f"  TRT logits[-1]  min={trt_logits[0,-1].min():.3f}  "
          f"max={trt_logits[0,-1].max():.3f}  "
          f"argmax={trt_next} ({processor.tokenizer.decode([trt_next])!r})")
    print(f"  TRT top-5 tokens: "
          + " ".join(f"{processor.tokenizer.decode([i])!r}({v:.2f})"
                     for v, i in zip(trt_top5.values.tolist(), trt_top5.indices.tolist())))

    diff = (hf_logits - trt_logits).abs()
    print(f"  |HF - TRT| logits  max={diff.max():.4f}  mean={diff.mean():.4f}")

    ok = hf_next == trt_next
    print(f"  First token {'MATCH  ' if ok else 'MISMATCH'} {PASS if ok else FAIL}  "
          f"HF={processor.tokenizer.decode([hf_next])!r}  "
          f"TRT={processor.tokenizer.decode([trt_next])!r}")

    del hf_model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(MODELS.keys()), default=["tiny"])
    args = ap.parse_args()

    device = torch.device("cuda")
    audio_array, sr, reference = load_audio_sample()

    for tag in args.models:
        print(f"\n{'='*60}\n  Diagnosing: {tag}\n{'='*60}")
        model_id   = MODELS[tag]
        engine_dir = Path(ENGINE_DIR) / tag
        processor  = WhisperProcessor.from_pretrained(model_id)

        trt_enc, hf_enc = check_encoder(processor, audio_array, sr, engine_dir, device)
        check_decoder_step1(processor, trt_enc, hf_enc, engine_dir, device)


if __name__ == "__main__":
    main()