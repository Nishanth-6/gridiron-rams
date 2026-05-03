"""
build_engine.py — Build Whisper TRT engines (full FP16)
──────────────────────────────────────────────────────────────────────────
Uses --fp16 to let TRT convert all eligible layers to FP16 automatically.
No graph surgery needed — TRT decides the optimal precision per layer.

Encoder: fully static shapes — no min/opt/max needed
Decoder: dynamic dec_seq  min=1  opt=OPT_DEC_SEQ  max=MAX_DEC_SEQ
"""

import argparse
import subprocess
import sys
from pathlib import Path

from config import (
    MODELS, ONNX_DIR, ENGINE_DIR,
    MIN_DEC_SEQ, OPT_DEC_SEQ, MAX_DEC_SEQ,
    BUILDER_OPT_LEVEL, WORKSPACE_MB,
)


# ── trtexec wrapper ───────────────────────────────────────────────────────────

def run_trtexec(cmd: list):
    print(f"\n  $ {' '.join(cmd)}\n")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        sys.exit(f"trtexec failed (rc={result.returncode})")


def build_encoder(onnx_path: Path, engine_path: Path):
    if engine_path.exists():
        print(f"    {engine_path.name} exists — skip")
        return

    engine_path.parent.mkdir(parents=True, exist_ok=True)

    run_trtexec([
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--fp16",
        "--skipInference",
        f"--memPoolSize=workspace:{WORKSPACE_MB}",
        f"--builderOptimizationLevel={BUILDER_OPT_LEVEL}",
    ])

    print(f"    ✓ {engine_path.name}  ({engine_path.stat().st_size/1e6:.1f} MB)")


def build_decoder(onnx_path: Path, engine_path: Path):
    if engine_path.exists():
        print(f"    {engine_path.name} exists — skip")
        return

    engine_path.parent.mkdir(parents=True, exist_ok=True)

    run_trtexec([
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--fp16",
        "--skipInference",
        f"--memPoolSize=workspace:{WORKSPACE_MB}",
        f"--builderOptimizationLevel={BUILDER_OPT_LEVEL}",
        f"--minShapes=input_ids:1x{MIN_DEC_SEQ}",
        f"--optShapes=input_ids:1x{OPT_DEC_SEQ}",
        f"--maxShapes=input_ids:1x{MAX_DEC_SEQ}",
    ])

    print(f"    ✓ {engine_path.name}  ({engine_path.stat().st_size/1e6:.1f} MB)")


# ── Per-model pipeline ────────────────────────────────────────────────────────

def build_model(tag: str, cleanup: bool, force: bool = False):
    onnx_dir   = Path(ONNX_DIR)   / tag
    engine_dir = Path(ENGINE_DIR) / tag
    engine_dir.mkdir(parents=True, exist_ok=True)

    enc_onnx   = onnx_dir   / "encoder.onnx"
    dec_onnx   = onnx_dir   / "decoder.onnx"
    enc_engine = engine_dir / "encoder.trt"
    dec_engine = engine_dir / "decoder.trt"

    if force:
        enc_engine.unlink(missing_ok=True)
        dec_engine.unlink(missing_ok=True)

    if enc_engine.exists() and dec_engine.exists():
        print(f"  [{tag}] Both engines exist — skipping (use --force to rebuild)")
        print(f"     encoder.trt   {enc_engine.stat().st_size/1e6:.1f} MB")
        print(f"     decoder.trt   {dec_engine.stat().st_size/1e6:.1f} MB")
        return

    for p in [enc_onnx, dec_onnx]:
        if not p.exists():
            sys.exit(f"ONNX file missing: {p}\nRun: python export_onnx.py --models {tag}")

    print(f"\n  Building encoder (full FP16) …")
    build_encoder(enc_onnx, enc_engine)

    print(f"\n  Building decoder (full FP16) …")
    build_decoder(dec_onnx, dec_engine)

    if cleanup:
        for f in [enc_onnx, dec_onnx]:
            if f.exists():
                f.unlink()
                print(f"  Removed: {f}")

    print(f"\n  ✓  Engines ready in {engine_dir}/")
    print(f"     encoder.trt   {enc_engine.stat().st_size/1e6:.1f} MB")
    print(f"     decoder.trt   {dec_engine.stat().st_size/1e6:.1f} MB")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Build Whisper TRT FP16 engines")
    ap.add_argument("--models", nargs="+", choices=list(MODELS.keys()) + ["all"],
                    default=["all"])
    ap.add_argument("--cleanup", action="store_true",
                    help="Delete ONNX files after successful engine build")
    ap.add_argument("--force", action="store_true",
                    help="Rebuild engines even if they already exist")
    args = ap.parse_args()

    tags = list(MODELS.keys()) if "all" in args.models else args.models
    print(f"Building TRT FP16 engines for: {tags}")
    Path(ENGINE_DIR).mkdir(parents=True, exist_ok=True)

    for tag in tags:
        print(f"\n{'='*56}\n  {tag}\n{'='*56}")
        build_model(tag, cleanup=args.cleanup, force=args.force)

    print("\n✓ All engines built (full FP16 via --fp16).")


if __name__ == "__main__":
    main()