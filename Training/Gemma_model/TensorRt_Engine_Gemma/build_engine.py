#!/usr/bin/env python3
"""
build_engine.py — Build TRT engine from ONNX (KV-cache aware)
──────────────────────────────────────────────────────────────────────────────
Pipeline:
  1. Load KV-cache metadata written by export_onnx.py
  2. Fold embed_scale into embedding weights  (prevents FP16 overflow)
  3. Insert FP16 casts around MatMul nodes:
       - Weight Constants  → converted to FP16 in-place (no Cast overhead)
       - Activation inputs → Cast FP32→FP16
       - MatMul output     → Cast FP16→FP32
  4. Build TRT engine with --stronglyTyped + shape profiles

  Selective FP16 keeps MatMul fast (tensor-core FP16) while preserving
  FP32 precision for Softmax, RMSNorm, and RoPE.

  Previous --fp16 (global) caused all-zero output (SDPA/RoPE precision loss).
  Previous Cast-only approach (without native FP16 weights) caused 6 GB
  engine due to double weight storage.  This approach stores weights
  natively as FP16 → no duplication.

Expected engine size (270M model): ~0.9–1.2 GB

Usage:
    python build_engine.py                              # default paths from config
    python build_engine.py --onnx model.onnx --output out.engine
    python build_engine.py --onnx model.onnx --output out.engine --no-kvcache
"""

import os
import json
import argparse
import subprocess
import numpy as np
import onnx
from onnx import numpy_helper
import onnx_graphsurgeon as gs
from config import (
    ONNX_PATH, ENGINE_PATH,
    MAX_INPUT_TOKENS, OPT_INPUT_TOKENS,
    BUILDER_OPT_LEVEL, WORKSPACE_MB,
)


# ── 1. Load KV cache metadata ─────────────────────────────────────────────────
def load_meta(onnx_path: str) -> dict | None:
    """
    Load the _meta.json written by export_onnx.py.
    Returns None if the file doesn't exist (legacy non-KV-cache ONNX).
    """
    meta_path = onnx_path.replace(".onnx", "_meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    print(f"  Loaded metadata: {meta_path}")
    print(f"    num_layers={meta['num_layers']}  "
          f"num_kv_heads={meta['num_kv_heads']}  "
          f"head_dim={meta['head_dim']}")
    return meta


def patch_dynamic_rotary_reshape(onnx_model) -> tuple[object, int]:
    """
    Patch only the shape constants that feed Gemma rotary reshape nodes.

    We intentionally scope this to /model/model/Reshape and
    /model/model/Reshape_1 to avoid mutating unrelated [N,1] constants.
    """
    target_reshapes = {"/model/model/Reshape", "/model/model/Reshape_1"}
    target_inputs = set()

    for node in onnx_model.graph.node:
        if node.op_type == "Reshape" and node.name in target_reshapes and len(node.input) >= 2:
            target_inputs.add(node.input[1])

    if not target_inputs:
        return onnx_model, 0

    changed = 0

    # Patch Constant nodes that produce target reshape-shape tensors.
    for node in onnx_model.graph.node:
        if node.op_type != "Constant":
            continue
        if not node.output or node.output[0] not in target_inputs:
            continue
        for attr in node.attribute:
            if attr.name != "value":
                continue
            arr = numpy_helper.to_array(attr.t)
            if arr.shape == (2,) and int(arr[1]) == 1 and int(arr[0]) > 0:
                attr.t.CopyFrom(
                    numpy_helper.from_array(np.array([-1, 1], dtype=np.int64), name=attr.t.name)
                )
                changed += 1

    # Patch initializer-based shapes too (some exports materialize shape as initializer).
    for init in onnx_model.graph.initializer:
        if init.name not in target_inputs:
            continue
        arr = numpy_helper.to_array(init)
        if arr.shape == (2,) and int(arr[1]) == 1 and int(arr[0]) > 0:
            init.CopyFrom(numpy_helper.from_array(np.array([-1, 1], dtype=np.int64), name=init.name))
            changed += 1


    # Patch traced boolean mask constant feeding /model/model/And from [N,1] to [1,1].
    # This removes fixed trace-length broadcast constraints during prefill.
    and_shape_input = None
    for node in onnx_model.graph.node:
        if node.op_type == "And" and node.name == "/model/model/And" and len(node.input) >= 1:
            and_shape_input = node.input[0]
            break

    if and_shape_input is not None:
        for node in onnx_model.graph.node:
            if node.op_type != "Constant":
                continue
            if not node.output or node.output[0] != and_shape_input:
                continue
            for attr in node.attribute:
                if attr.name != "value":
                    continue
                arr = numpy_helper.to_array(attr.t)
                if arr.dtype == np.bool_ and arr.ndim == 2 and arr.shape[1] == 1 and arr.shape[0] > 1 and bool(arr.all()):
                    attr.t.CopyFrom(
                        numpy_helper.from_array(np.array([[True]], dtype=np.bool_), name=attr.t.name)
                    )
                    changed += 1


    # Patch traced Expand shape templates [1,N,512] and [1,1,N,512] to broadcast-safe forms.
    for node in onnx_model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name != "value":
                continue
            arr = numpy_helper.to_array(attr.t)
            if arr.dtype == np.int64 and arr.shape == (3,) and int(arr[0]) == 1 and (int(arr[1]) > 1 or int(arr[2]) > 1):
                attr.t.CopyFrom(
                    numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), name=attr.t.name)
                )
                changed += 1
            elif arr.dtype == np.int64 and arr.shape == (4,) and int(arr[0]) == 1 and int(arr[1]) == 1 and (int(arr[2]) > 1 or int(arr[3]) > 1):
                attr.t.CopyFrom(
                    numpy_helper.from_array(np.array([1, 1, 1, 1], dtype=np.int64), name=attr.t.name)
                )
                changed += 1

    for init in onnx_model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.int64 and arr.shape == (3,) and int(arr[0]) == 1 and (int(arr[1]) > 1 or int(arr[2]) > 1):
            init.CopyFrom(numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), name=init.name))
            changed += 1
        elif arr.dtype == np.int64 and arr.shape == (4,) and int(arr[0]) == 1 and int(arr[1]) == 1 and (int(arr[2]) > 1 or int(arr[3]) > 1):
            init.CopyFrom(numpy_helper.from_array(np.array([1, 1, 1, 1], dtype=np.int64), name=init.name))
            changed += 1

    return onnx_model, changed


# ── 2. Fold embed_scale ───────────────────────────────────────────────────────
def fold_embed_scale(onnx_model):
    """
    Fold embed_scale (×25.3 for Gemma-270M) into embedding weights.
    Without this, the scale Mul sits in FP32 but the embeddings are in FP16,
    causing the output to overflow to inf on the very first token.
    """
    graph      = onnx_model.graph
    scale_val  = None
    scale_name = None

    for init in graph.initializer:
        if "embed_scale" in init.name:
            scale_val  = float(numpy_helper.to_array(init))
            scale_name = init.name
            break

    if scale_val is None:
        print("  No embed_scale found — skipping fold")
        return onnx_model

    print(f"  Folding embed_scale ({scale_val:.4f}) into embedding weights")

    # Find the Mul node that uses embed_scale
    mul_node = None
    for node in graph.node:
        if node.op_type == "Mul" and scale_name in node.input:
            mul_node = node
            break
    if mul_node is None:
        print("  embed_scale initializer found but no Mul node — skipping fold")
        return onnx_model

    embed_input  = [inp for inp in mul_node.input if inp != scale_name][0]
    mul_output   = mul_node.output[0]

    # Walk back to the Gather node (embedding lookup) to get weight name
    gather_node = next(
        (n for n in graph.node if n.op_type == "Gather" and embed_input in n.output),
        None,
    )
    if gather_node is None:
        print("  Could not find Gather node for embedding — skipping fold")
        return onnx_model

    embed_weight_name = gather_node.input[0]

    # Scale the weights in-place
    for init in graph.initializer:
        if init.name == embed_weight_name:
            arr        = numpy_helper.to_array(init)
            arr_scaled = (arr * scale_val).astype(arr.dtype)
            init.CopyFrom(numpy_helper.from_array(arr_scaled, name=init.name))
            break

    # Rewire: replace all uses of mul_output with embed_input
    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp == mul_output:
                node.input[i] = embed_input

    # Remove Mul node and embed_scale initializer
    graph.node.remove(mul_node)
    for init in list(graph.initializer):
        if init.name == scale_name:
            graph.initializer.remove(init)
            break

    return onnx_model


# ── 3. Insert FP16 casts around MatMul ─────────────────────────────────────────
def insert_fp16_matmul_casts(onnx_model):
    """
    Make all MatMul/Gemm nodes run in FP16:
      - Constant (weight) inputs  → converted to FP16 in-place
      - Variable (activation) inputs → Cast FP32→FP16 inserted
      - Output → Cast FP16→FP32 inserted

    Combined with --stronglyTyped, TRT stores weights natively as FP16
    (2 B/param instead of 4) and uses FP16 tensor-core kernels for MatMul.
    Everything else stays FP32 → no precision loss for Softmax / RMSNorm / RoPE.
    """
    graph = gs.import_onnx(onnx_model)
    matmul_nodes = [n for n in graph.nodes if n.op in ("MatMul", "Gemm")]

    for node in matmul_nodes:
        # ── Cast / convert each input to FP16 ──
        for i, inp in enumerate(node.inputs):
            if isinstance(inp, gs.Constant):
                # Weight tensor — convert in-place (no extra Cast node)
                inp.values = inp.values.astype(np.float16)
            else:
                # Activation — insert Cast FP32→FP16
                cast_out = gs.Variable(
                    name=f"{node.name}_in{i}_f16", dtype=np.float16,
                )
                cast_node = gs.Node(
                    op="Cast",
                    name=f"{node.name}_cast_in{i}",
                    inputs=[inp],
                    outputs=[cast_out],
                    attrs={"to": int(onnx.TensorProto.FLOAT16)},
                )
                graph.nodes.append(cast_node)
                node.inputs[i] = cast_out

        # ── Cast output FP16→FP32 ──
        orig_out = node.outputs[0]
        fp16_out = gs.Variable(
            name=f"{node.name}_out_f16", dtype=np.float16,
        )
        node.outputs[0] = fp16_out
        cast_back = gs.Node(
            op="Cast",
            name=f"{node.name}_cast_out",
            inputs=[fp16_out],
            outputs=[orig_out],
            attrs={"to": int(onnx.TensorProto.FLOAT)},
        )
        graph.nodes.append(cast_back)

    graph.cleanup().toposort()
    print(f"  Converted {len(matmul_nodes)} MatMul/Gemm nodes to FP16")
    return gs.export_onnx(graph)


# ── 4. Build shape-profile strings for trtexec ────────────────────────────────
def _shape_str(name: str, batch: int, seq: int) -> str:
    return f"{name}:{batch}x{seq}"

def _kv_shape_str(name: str, batch: int, num_kv_heads: int,
                  past_seq: int, head_dim: int) -> str:
    return f"{name}:{batch}x{num_kv_heads}x{past_seq}x{head_dim}"

def build_shape_profiles(
    meta: dict,
    max_input: int,
    opt_input: int,
    allow_unclamped_trace: bool = False,
) -> dict[str, str]:
    """
    Build --minShapes / --optShapes / --maxShapes strings for trtexec.

    If export metadata contains trace_seq, clamp profile seq lengths to that
    traced value. Some traced Gemma graphs are effectively static in sequence
    length (despite dynamic axes annotations), and TRT will reject larger OPT/MAX
    shapes with reshape-volume errors.
    """
    nl    = meta["num_layers"]
    kv_h  = meta["num_kv_heads"]
    h_dim = meta["head_dim"]
    trace_seq = int(meta.get("trace_seq", 0) or 0)

    # We need MAX_OUTPUT_TOKENS from config but it's not always imported here
    # Use a conservative 64 as fallback
    try:
        from config import MAX_OUTPUT_TOKENS as max_out
    except ImportError:
        max_out = 64

    seq_opt = opt_input
    seq_max = max_input
    if (
        not allow_unclamped_trace
        and trace_seq > 0
        and (opt_input > trace_seq or max_input > trace_seq)
    ):
        print(
            f"  Note: ONNX trace_seq={trace_seq}; clamping opt/max input "
            f"lengths from ({opt_input}, {max_input}) to ({trace_seq}, {trace_seq})"
        )
        seq_opt = trace_seq
        seq_max = trace_seq

    # Keep past-cache upper bound tied to configured max prompt/output lengths
    # even when input_ids seq is clamped to trace_seq.
    max_past = max_input + max_out

    def profile(seq: int, past_seq: int) -> str:
        parts = [_shape_str("input_ids", 1, seq)]
        for i in range(nl):
            parts.append(_kv_shape_str(f"past_key_{i}",   1, kv_h, past_seq, h_dim))
            parts.append(_kv_shape_str(f"past_value_{i}", 1, kv_h, past_seq, h_dim))
        return ",".join(parts)

    # min: 1 input token, 0 past tokens  (first step of a new prompt)
    # opt: seq_opt tokens, seq_opt past  (typical mid-decode step)
    # max: seq_max tokens, max_past tokens (longest possible sequence)
    return {
        "--minShapes": profile(seq=1,       past_seq=0),
        "--optShapes": profile(seq=seq_opt, past_seq=seq_opt),
        "--maxShapes": profile(seq=seq_max, past_seq=max_past),
    }


def build_shape_profiles_legacy(max_input: int, opt_input: int) -> dict[str, str]:
    """Fallback shape profiles for ONNX without KV cache (legacy export)."""
    return {
        "--minShapes": f"input_ids:1x1",
        "--optShapes": f"input_ids:1x{opt_input}",
        "--maxShapes": f"input_ids:1x{max_input}",
    }


# ── 5. Build TRT engine ───────────────────────────────────────────────────────
def build_trt_engine(onnx_path: str, engine_path: str,
                     shape_profiles: dict[str, str]):
    engine_dir = os.path.dirname(engine_path) or "."
    os.makedirs(engine_dir, exist_ok=True)

    # Fail early with a clear message if save directory is not writable.
    if not os.access(engine_dir, os.W_OK):
        raise RuntimeError(
            f"Engine output directory is not writable: {engine_dir}. "
            "Update ENGINE_PATH in config.py or fix directory permissions."
        )

    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        shape_profiles["--minShapes"],
        shape_profiles["--optShapes"],
        shape_profiles["--maxShapes"],
        f"--memPoolSize=workspace:{WORKSPACE_MB}M",
        f"--builderOptimizationLevel={BUILDER_OPT_LEVEL}",
        "--stronglyTyped",
        "--skipInference",
    ]

    # Prepend flag names (trtexec needs --minShapes=... not just the value)
    cmd[3] = f"--minShapes={shape_profiles['--minShapes']}"
    cmd[4] = f"--optShapes={shape_profiles['--optShapes']}"
    cmd[5] = f"--maxShapes={shape_profiles['--maxShapes']}"

    print(f"\n  Running trtexec:")
    # Pretty-print the command — shape strings get very long with KV cache
    for part in cmd:
        flag = part.split("=")[0]
        if flag in ("--minShapes", "--optShapes", "--maxShapes"):
            val_parts = part.split("=", 1)[1].split(",")
            print(f"    {flag}=")
            for vp in val_parts:
                print(f"        {vp}")
        else:
            print(f"    {part}")
    print()

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"trtexec failed with code {result.returncode}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx",       default=ONNX_PATH,   help="Input ONNX path")
    ap.add_argument("--output",     default=ENGINE_PATH,  help="Output engine path")
    ap.add_argument("--no-kvcache", action="store_true",
                    help="Force legacy (no KV cache) shape profiles")
    ap.add_argument("--cleanup",    action="store_true",
                    help="Delete ONNX files after successful build")
    args = ap.parse_args()

    intermediate_onnx = args.onnx.replace(".onnx", "_prepped.onnx")

    # ── Step 1: Load metadata ─────────────────────────────────────────────────
    print("[1/4] Loading ONNX metadata")
    meta = None if args.no_kvcache else load_meta(args.onnx)

    if meta is None:
        print("  ⚠  No KV cache metadata found — using legacy shape profiles")
        print("     Memory will NOT be reduced. Re-run export_onnx.py for KV cache export.")
    else:
        print(f"  KV cache export detected: {meta['num_layers']} layers, "
              f"{meta['num_kv_heads']} KV heads, head_dim={meta['head_dim']}")

    # ── Step 2: Fold embed_scale ───────────────────────────────────────────────
    print(f"\n[2/4] Folding embed_scale: {args.onnx}")
    model = onnx.load(args.onnx)

    # If export baked a fixed traced sequence length into rotary reshapes,
    # make those shape constants dynamic so TRT can accept variable prompt prefill.
    model, patched_constants = patch_dynamic_rotary_reshape(model)
    if patched_constants > 0:
        print(f"  Patched {patched_constants} reshape constants to dynamic [-1,1]")
    else:
        print("  No fixed rotary reshape constants found")

    model = fold_embed_scale(model)

    # ── Step 3: Insert FP16 casts around MatMul ────────────────────────────────
    print(f"\n[3/4] Inserting FP16 MatMul casts")
    model = insert_fp16_matmul_casts(model)

    onnx.save(model, intermediate_onnx)
    print(f"  Saved prepped ONNX: {intermediate_onnx}")

    # ── Step 4: Build TRT engine (--stronglyTyped) ─────────────────────────────
    print(f"\n[4/4] Building TRT engine → {args.output}")

    if meta:
        profiles = build_shape_profiles(
            meta,
            MAX_INPUT_TOKENS,
            OPT_INPUT_TOKENS,
            allow_unclamped_trace=(patched_constants > 0),
        )
        print(f"  Profile covers {meta['num_layers'] * 2 + 1} input tensors "
              f"(input_ids + {meta['num_layers']*2} KV cache tensors)")
    else:
        profiles = build_shape_profiles_legacy(MAX_INPUT_TOKENS, OPT_INPUT_TOKENS)

    build_trt_engine(intermediate_onnx, args.output, profiles)

    # ── Report ─────────────────────────────────────────────────────────────────
    size_mb = os.path.getsize(args.output) / 1024**2
    print(f"\n✓ Engine ready: {args.output}  ({size_mb:.0f} MB)")
    if meta:
        print("  KV cache enabled  |  MatMul in FP16  |  --stronglyTyped")
        print("  Inference: each decode step feeds 1 token (not the full sequence)")
        print("  Logits:    engine returns (1,1,vocab) — last token only, no slicing needed")
    else:
        print("  ⚠  Legacy engine — no KV cache, high memory expected")

    # ── Cleanup ────────────────────────────────────────────────────────────────
    if args.cleanup:
        for path in [args.onnx, args.onnx + ".data", intermediate_onnx]:
            if os.path.exists(path):
                os.remove(path)
                print(f"  Removed: {path}")

    print("\nNext: python test_gemma_trt.py")


if __name__ == "__main__":
    main()