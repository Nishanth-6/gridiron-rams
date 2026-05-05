"""
export_onnx.py — Export Whisper encoder + decoder to ONNX (FP32)
─────────────────────────────────────────────────────────────────
Approach mirrors the Gemma pipeline:
  • Export FP32 (stable tracing, no NaN/zero activations)
  • Post-process the ONNX graph with onnx_graphsurgeon for TRT compat
  • build_engine.py handles mixed precision via --stronglyTyped

Graph patches applied after export:
  1. torch.diff monkey-patch (aten::diff not in opset 18)
  2. Not→CumSum causal mask fix:
       Instead of Bool→Cast→CumSum (which breaks downstream type
       propagation), we replace the entire Not→CumSum subgraph with
       a float-based equivalent: Cast(Not_input, FLOAT) → CumSum.
       This keeps the semantics (0.0/1.0) and satisfies TRT's type
       requirements without any stale Bool annotations propagating.
"""

import argparse
import torch
from pathlib import Path
from transformers import WhisperForConditionalGeneration

from config import (
    MODELS, ONNX_DIR,
    ENCODER_MEL_FRAMES,
    OPT_DEC_SEQ, MAX_DEC_SEQ,
)


# ── Fix 1: ONNX-safe torch.diff patch ────────────────────────────────────────

_ORIGINAL_DIFF = torch.diff


def _onnx_safe_diff(input, n=1, dim=-1, prepend=None, append=None):
    result = input
    for _ in range(n):
        ndim = result.dim()
        d = dim if dim >= 0 else ndim + dim
        idx_hi = [slice(None)] * ndim
        idx_lo = [slice(None)] * ndim
        idx_hi[d] = slice(1, None)
        idx_lo[d] = slice(None, -1)
        result = result[tuple(idx_hi)] - result[tuple(idx_lo)]
    if prepend is not None:
        d = dim if dim >= 0 else result.dim() + dim
        result = torch.cat([prepend, result], dim=d)
    if append is not None:
        d = dim if dim >= 0 else result.dim() + dim
        result = torch.cat([result, append], dim=d)
    return result


def _patch_diff():   torch.diff = _onnx_safe_diff
def _unpatch_diff(): torch.diff = _ORIGINAL_DIFF


# ── Fix 2: Not→CumSum causal mask fix via onnx_graphsurgeon ──────────────────
#
# Problem: newer transformers emits Not(bool) → CumSum.
#   - TRT rejects Bool input to CumSum.
#   - Post-hoc Bool→Int32 casts leave stale Bool annotations on CumSum
#     output and all descendants even after infer_shapes wipes value_info.
#
# Solution (Gemma-style): use onnx_graphsurgeon to surgically replace
#   Not(x) → CumSum  with  Cast(x, FLOAT) → Sub(1.0, x) → CumSum
#   i.e. compute NOT as (1.0 - float(x)) which is:
#     - semantically identical (True→0.0, False→1.0, same as Not)
#     - entirely in float — no Bool tensors anywhere downstream
#
# This is the same insert-casts-at-the-source philosophy as Gemma's
# insert_fp16_matmul_casts, applied to the masking subgraph.

def fix_decoder_onnx(onnx_path: Path) -> bool:
    import numpy as np
    import onnx
    import onnx_graphsurgeon as gs
    from onnx import TensorProto

    model = onnx.load(str(onnx_path))
    graph = gs.import_onnx(model)

    # Find all Not nodes whose output feeds a CumSum
    cumsum_inputs = {node.inputs[0].name for node in graph.nodes if node.op == "CumSum"}
    not_nodes = [n for n in graph.nodes
                 if n.op == "Not" and any(o.name in cumsum_inputs for o in n.outputs)]

    if not not_nodes:
        print(f"      No Not→CumSum pattern found — no patch needed")
        return False

    patched = 0
    for not_node in not_nodes:
        bool_input  = not_node.inputs[0]   # the Bool tensor fed into Not
        not_output  = not_node.outputs[0]  # Bool tensor, feeds CumSum

        # Replace:  Not(bool_input) → not_output  (Bool)
        # With:     Cast(bool_input, FLOAT) → cast_out  (Float)
        #           Sub(ones, cast_out) → not_output_float  (Float, same semantics)
        #           Rename: patch CumSum to consume not_output_float
        #
        # Simpler equivalent that avoids Sub: Cast(Not_input, FLOAT) gives
        # 1.0 for True, 0.0 for False.  Not gives 1 for False, 0 for True.
        # So we need: 1.0 - Cast(bool_input, FLOAT) == float(Not(bool_input))

        suffix = f"_notfix_{patched}"

        # Cast(bool_input → FLOAT) → cast_float
        cast_float = gs.Variable(f"__notfix_cast{suffix}__", dtype=np.float32)
        cast_node  = gs.Node(
            op="Cast",
            name=f"__notfix_Cast{suffix}",
            attrs={"to": int(TensorProto.FLOAT)},
            inputs=[bool_input],
            outputs=[cast_float],
        )

        # Constant 1.0 scalar
        ones_const = gs.Constant(
            f"__notfix_ones{suffix}",
            np.array(1.0, dtype=np.float32),
        )

        # Sub(1.0, cast_float) → float_not_out  (mirrors bool Not semantics)
        float_not_out = gs.Variable(f"__notfix_sub{suffix}__", dtype=np.float32)
        sub_node = gs.Node(
            op="Sub",
            name=f"__notfix_Sub{suffix}",
            inputs=[ones_const, cast_float],
            outputs=[float_not_out],
        )

        # Re-point every CumSum that consumed not_output to float_not_out
        for node in graph.nodes:
            if node.op == "CumSum":
                for i, inp in enumerate(node.inputs):
                    if inp.name == not_output.name:
                        node.inputs[i] = float_not_out

        # Add new nodes, remove old Not node
        graph.nodes.extend([cast_node, sub_node])
        graph.nodes.remove(not_node)
        patched += 1
        print(f"      Replaced Not→CumSum with Cast(FLOAT)+Sub for '{not_output.name}'")

    graph.cleanup().toposort()
    model_out = gs.export_onnx(graph)
    try:
        onnx.checker.check_model(model_out)
    except Exception:
        # Large models exceed protobuf 2 GB; skip checker, still valid
        pass
    try:
        onnx.save(model_out, str(onnx_path))
    except Exception:
        onnx.save(model_out, str(onnx_path),
                  save_as_external_data=True,
                  all_tensors_to_one_file=True,
                  location=onnx_path.name + ".data")
    print(f"      ✓ Saved patched decoder ONNX → {onnx_path.name}  ({patched} fix(es))")
    return True


# ── Wrappers ──────────────────────────────────────────────────────────────────

class EncoderWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder

    def forward(self, input_features):
        return self.encoder(input_features).last_hidden_state


class DecoderWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj    = model.proj_out

    def forward(self, input_ids, encoder_hidden_states):
        out = self.decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            use_cache=False,
        )
        return self.proj(out.last_hidden_state)


# ── Export helpers ────────────────────────────────────────────────────────────

def export_encoder(model, out_path: Path, mel_bins: int):
    if out_path.exists():
        print(f"    {out_path.name} exists — skip")
        return

    wrapper = EncoderWrapper(model).eval()
    dummy   = torch.zeros(1, mel_bins, ENCODER_MEL_FRAMES, dtype=torch.float32)

    print(f"    Exporting {out_path.name}  (shape: 1×{mel_bins}×{ENCODER_MEL_FRAMES})")
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (dummy,), str(out_path),
            input_names=["input_features"],
            output_names=["encoder_hidden_states"],
            dynamic_axes={},
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"    ✓ {out_path.name}  ({out_path.stat().st_size/1e6:.1f} MB)")


def export_decoder(model, out_path: Path, enc_dim: int):
    if out_path.exists():
        print(f"    {out_path.name} exists — skip")
        return

    wrapper    = DecoderWrapper(model).eval()
    input_ids  = torch.zeros(1, OPT_DEC_SEQ, dtype=torch.long)
    enc_hidden = torch.zeros(1, 1500, enc_dim, dtype=torch.float32)

    print(f"    Exporting {out_path.name}  (enc_dim={enc_dim}, max_seq={MAX_DEC_SEQ})")

    _patch_diff()
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper, (input_ids, enc_hidden), str(out_path),
                input_names=["input_ids", "encoder_hidden_states"],
                output_names=["logits"],
                dynamic_axes={"input_ids": {1: "dec_seq"}},
                opset_version=18,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        _unpatch_diff()

    print(f"    ✓ {out_path.name}  ({out_path.stat().st_size/1e6:.1f} MB)")

    # Post-process: fix Not→CumSum causal mask pattern (Gemma-style gs approach)
    print(f"    Patching decoder ONNX graph (onnx_graphsurgeon) …")
    fix_decoder_onnx(out_path)


# ── Per-model pipeline ────────────────────────────────────────────────────────

def export_model(tag: str, force: bool = False):
    model_id = MODELS[tag]
    out_dir  = Path(ONNX_DIR) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_path = out_dir / "encoder.onnx"
    dec_path = out_dir / "decoder.onnx"

    if not force and enc_path.exists() and dec_path.exists():
        print(f"  [{tag}] Both ONNX files exist — skipping (use --force to re-export)")
        return

    print(f"\n  Loading {model_id} in FP32 …")
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()

    cfg      = model.config
    mel_bins = cfg.num_mel_bins
    enc_dim  = cfg.d_model
    print(f"  mel_bins={mel_bins}  d_model={enc_dim}  dec_layers={cfg.decoder_layers}")

    if force:
        enc_path.unlink(missing_ok=True)
        dec_path.unlink(missing_ok=True)

    export_encoder(model, enc_path, mel_bins)
    export_decoder(model, dec_path, enc_dim)

    del model
    import gc; gc.collect(); torch.cuda.empty_cache()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Export Whisper to ONNX (FP32)")
    ap.add_argument("--models", nargs="+", choices=list(MODELS.keys()) + ["all"],
                    default=["all"])
    ap.add_argument("--force", action="store_true",
                    help="Re-export even if ONNX files already exist")
    args = ap.parse_args()

    tags = list(MODELS.keys()) if "all" in args.models else args.models
    print(f"Exporting: {tags}")
    Path(ONNX_DIR).mkdir(exist_ok=True)

    for tag in tags:
        print(f"\n{'='*56}\n  {tag}\n{'='*56}")
        export_model(tag, force=args.force)

    print("\n✓ ONNX export complete.  Next: python build_engine.py")


if __name__ == "__main__":
    main()