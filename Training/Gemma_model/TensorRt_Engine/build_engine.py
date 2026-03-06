#!/usr/bin/env python3
"""
build_engine.py — Build mixed-precision TRT engine from ONNX
─────────────────────────────────────────────────────────────
Pipeline:
  1. Fold Gemma's embed_scale (×25.3) into embedding weights
  2. Insert FP16 casts around MatMul nodes (compute-heavy, FP16-safe)
  3. Build TRT engine with --stronglyTyped (MatMul=FP16, RMSNorm/Softmax=FP32)

Usage:
    python build_engine.py                          # default paths
    python build_engine.py --onnx path/to/model.onnx --output path/to/engine
"""
import os
import argparse
import subprocess
import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnx import numpy_helper
from config import (
    ONNX_PATH, ENGINE_PATH,
    MAX_INPUT_TOKENS, OPT_INPUT_TOKENS,
    BUILDER_OPT_LEVEL, WORKSPACE_MB,
)


def fold_embed_scale(onnx_model):
    """Fold embed_scale into embedding weights to prevent FP16 overflow."""
    graph = onnx_model.graph

    scale_val, scale_name = None, None
    for init in graph.initializer:
        if "embed_scale" in init.name:
            scale_val = float(numpy_helper.to_array(init))
            scale_name = init.name
            break

    if scale_val is None:
        print("  No embed_scale found — skipping fold")
        return onnx_model

    print(f"  Folding embed_scale ({scale_val:.4f}) into embedding weights")

    mul_node = None
    for node in graph.node:
        if node.op_type == "Mul" and scale_name in node.input:
            mul_node = node
            break

    embed_input = [inp for inp in mul_node.input if inp != scale_name][0]
    mul_output = mul_node.output[0]

    gather_node = next(n for n in graph.node if n.op_type == "Gather" and embed_input in n.output)
    embed_weight_name = gather_node.input[0]

    for init in graph.initializer:
        if init.name == embed_weight_name:
            arr = numpy_helper.to_array(init)
            arr_scaled = (arr * scale_val).astype(arr.dtype)
            init.CopyFrom(numpy_helper.from_array(arr_scaled, name=init.name))
            break

    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp == mul_output:
                node.input[i] = embed_input

    graph.node.remove(mul_node)
    for init in list(graph.initializer):
        if init.name == scale_name:
            graph.initializer.remove(init)
            break

    return onnx_model


def insert_fp16_matmul_casts(onnx_model):
    """Insert explicit Cast(FP16) around MatMul nodes for mixed precision."""
    graph = gs.import_onnx(onnx_model)

    cast_count = 0
    for node in list(graph.nodes):
        if node.op != "MatMul":
            continue

        new_inputs = []
        for inp in node.inputs:
            cast_in = gs.Variable(
                name=f"{node.name}_cast_in_{len(new_inputs)}_fp16",
                dtype=np.float16,
            )
            cast_node = gs.Node(
                op="Cast", name=f"{node.name}_cast_in_{len(new_inputs)}",
                attrs={"to": int(onnx.TensorProto.FLOAT16)},
                inputs=[inp], outputs=[cast_in],
            )
            graph.nodes.append(cast_node)
            new_inputs.append(cast_in)
        node.inputs = new_inputs

        old_output = node.outputs[0]
        matmul_fp16_out = gs.Variable(
            name=f"{node.name}_fp16_out", dtype=np.float16,
        )
        node.outputs = [matmul_fp16_out]

        cast_out = gs.Node(
            op="Cast", name=f"{node.name}_cast_out",
            attrs={"to": int(onnx.TensorProto.FLOAT)},
            inputs=[matmul_fp16_out], outputs=[old_output],
        )
        graph.nodes.append(cast_out)
        cast_count += 1

    print(f"  Inserted FP16 casts around {cast_count} MatMul nodes")
    graph.cleanup().toposort()
    return gs.export_onnx(graph)


def build_trt_engine(onnx_path, engine_path):
    """Build TRT engine using trtexec with --stronglyTyped."""
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--stronglyTyped",
        f"--minShapes=input_ids:1x1",
        f"--optShapes=input_ids:1x{OPT_INPUT_TOKENS}",
        f"--maxShapes=input_ids:1x{MAX_INPUT_TOKENS}",
        f"--memPoolSize=workspace:{WORKSPACE_MB}",
        f"--builderOptimizationLevel={BUILDER_OPT_LEVEL}",
        "--skipInference",
    ]
    print(f"  Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"trtexec failed with code {result.returncode}")


def main():
    ap = argparse.ArgumentParser(description="Build mixed-precision TRT engine from ONNX")
    ap.add_argument("--onnx",   default=ONNX_PATH,   help="Input ONNX model path")
    ap.add_argument("--output", default=ENGINE_PATH,  help="Output TRT engine path")
    ap.add_argument("--cleanup", action="store_true", help="Delete ONNX files after build")
    args = ap.parse_args()

    tmp_onnx = args.onnx.replace(".onnx", "_mixed.onnx")

    print(f"[1/3] Loading and folding embed_scale: {args.onnx}")
    model = onnx.load(args.onnx)
    model = fold_embed_scale(model)

    print(f"[2/3] Inserting mixed-precision FP16 casts around MatMul nodes")
    model = insert_fp16_matmul_casts(model)
    onnx.save(model, tmp_onnx)
    print(f"  Saved intermediate ONNX: {tmp_onnx}")

    print(f"[3/3] Building TRT engine → {args.output}")
    build_trt_engine(tmp_onnx, args.output)

    size_mb = os.path.getsize(args.output) / 1024**2
    print(f"\n✓ Engine ready: {args.output} ({size_mb:.0f} MB)")

    if args.cleanup:
        for f in [args.onnx, args.onnx + ".data", tmp_onnx]:
            if os.path.exists(f):
                os.remove(f)
                print(f"  Removed: {f}")
        print("✓ ONNX files cleaned up")


if __name__ == "__main__":
    main()
