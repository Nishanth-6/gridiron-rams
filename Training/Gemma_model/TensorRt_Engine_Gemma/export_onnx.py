#!/usr/bin/env python3
"""
export_onnx.py — Export fine-tuned Gemma to ONNX with KV cache
───────────────────────────────────────────────────────────────
Why KV cache matters:
  Without it: every decode step feeds the full growing sequence → O(seq²) memory.
  With it:    every decode step feeds exactly 1 token → O(seq) memory.
  On a 270M model with vocab=256K this drops runtime GPU from ~6 GB to ~1.5 GB.

What this exports:
  Inputs  : input_ids (1, 1)  +  past_key_i / past_value_i  (1, kv_heads, past_seq, head_dim)
  Outputs : logits    (1, 1, vocab)  +  present_key_i / present_value_i
            └── logits is LAST-TOKEN ONLY — no need to slice in inference code

  A companion JSON (gemma_kvcache_meta.json) is saved alongside the ONNX.
  build_engine.py reads it to construct trtexec shape profiles automatically.

Usage:
    python export_onnx.py
    python export_onnx.py --model /path/to/hf_model --output model.onnx
"""

import os
import json
import argparse
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import MODEL_DIR, ONNX_PATH, OPT_INPUT_TOKENS


# ── Wrapper: flattens KV cache so ONNX sees plain tensors ────────────────────
class GemmaWithKVCache(nn.Module):
    """
    Wraps HF Gemma to accept/return flattened past_key_values.

    ONNX cannot handle tuple-of-tuples natively, so we flatten:
      past_key_values  = ((k0,v0), (k1,v1), ...)
      → flat inputs    =  [k0, v0, k1, v1, ...]
      → flat outputs   =  [k0', v0', k1', v1', ...]

    Also: we return logits[:, -1:, :] (last token only).
    This avoids allocating (1, seq_len, 256128) float32 per step.
    At seq_len=384 that's ~393 MB saved every decode step.
    """

    def __init__(self, model: AutoModelForCausalLM):
        super().__init__()
        self.model      = model
        self.num_layers = model.config.num_hidden_layers

    def forward(self, input_ids: torch.Tensor, *flat_past_kv: torch.Tensor):
        # Gemma3 (recent transformers) requires a DynamicCache, not tuple-of-tuples.
        # DynamicCache.update() registers each layer's KV tensors by index.
        # Imported inside forward so the module-level import doesn't fail on
        # older transformers that lack this class.
        from transformers.cache_utils import DynamicCache  # noqa: PLC0415
        cache = DynamicCache()
        for i in range(self.num_layers):
            cache.update(
                flat_past_kv[i * 2],        # key   for layer i
                flat_past_kv[i * 2 + 1],    # value for layer i
                layer_idx=i,
            )

        out = self.model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
        )

        # Last-token logits only: (1, seq, vocab) → (1, 1, vocab)
        # Avoids materialising 384 × 256128 × 4B = ~393 MB per decode step.
        last_logits = out.logits[:, -1:, :]

        # Extract KV tensors from the returned cache.
        # transformers ≥4.56 uses DynamicCache with .layers[i].keys/.values
        flat_present = []
        returned_cache = out.past_key_values
        for i in range(self.num_layers):
            flat_present.append(returned_cache.layers[i].keys)
            flat_present.append(returned_cache.layers[i].values)

        return (last_logits, *flat_present)


# ── Helpers ───────────────────────────────────────────────────────────────────
def read_kv_config(model) -> dict:
    """
    Read KV cache dimensions from model config.
    Works for both standard MHA (num_kv_heads == num_heads)
    and GQA (num_kv_heads < num_heads).
    """
    cfg = model.config
    num_layers   = cfg.num_hidden_layers
    num_kv_heads = getattr(cfg, "num_key_value_heads",
                           getattr(cfg, "num_heads", cfg.num_attention_heads))

    # head_dim: explicit field (Gemma3) or derived
    if hasattr(cfg, "head_dim"):
        head_dim = cfg.head_dim
    else:
        head_dim = cfg.hidden_size // cfg.num_attention_heads

    return {
        "num_layers":   num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim":          head_dim,
    }


def build_io_names(num_layers: int) -> tuple[list[str], list[str]]:
    input_names  = ["input_ids"]
    output_names = ["logits"]
    for i in range(num_layers):
        input_names  += [f"past_key_{i}",    f"past_value_{i}"]
        output_names += [f"present_key_{i}", f"present_value_{i}"]
    return input_names, output_names


def build_dynamic_axes(num_layers: int) -> dict:
    axes = {
        "input_ids": {0: "batch", 1: "seq_len"},
        "logits":    {0: "batch", 1: "seq_len"},
    }
    for i in range(num_layers):
        for prefix in ("past_key", "past_value"):
            axes[f"{prefix}_{i}"] = {0: "batch", 2: "past_seq_len"}
        for prefix in ("present_key", "present_value"):
            axes[f"{prefix}_{i}"] = {0: "batch", 2: "present_seq_len"}
    return axes


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",     default=MODEL_DIR,  help="HF model path")
    ap.add_argument("--output",    default=ONNX_PATH,  help="Output ONNX path")
    ap.add_argument("--trace-seq", default=OPT_INPUT_TOKENS, type=int,
                    help="Sequence length used for tracing (>=1, not measured at runtime)")
    args = ap.parse_args()

    # ── Load in FP32 ─────────────────────────────────────────────────────────
    # BF16 collapses small activations to zero during ONNX tracing.
    # TRT handles its own precision internally after import.
    # NOTE: `dtype` not `torch_dtype` — the latter is deprecated in recent transformers.
    print(f"Loading model in FP32: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32,        # not torch_dtype — deprecated
        device_map="cuda",
    )
    model.config.use_cache = True   # must be True for KV cache export
    model.eval()                    # must be BEFORE wrapping and tracing

    # ── Read KV dimensions ────────────────────────────────────────────────────
    kv_cfg = read_kv_config(model)
    num_layers   = kv_cfg["num_layers"]
    num_kv_heads = kv_cfg["num_kv_heads"]
    head_dim     = kv_cfg["head_dim"]

    print(f"  num_layers   = {num_layers}")
    print(f"  num_kv_heads = {num_kv_heads}  (GQA)" if num_kv_heads < model.config.num_attention_heads
          else f"  num_kv_heads = {num_kv_heads}  (MHA)")
    print(f"  head_dim     = {head_dim}")

    # ── Wrap model ────────────────────────────────────────────────────────────
    wrapper = GemmaWithKVCache(model)
    wrapper.eval()                  # eval on the wrapper itself, not just the inner model

    # ── Dummy inputs for tracing ──────────────────────────────────────────────
    # We trace with trace_seq input tokens and trace_seq past tokens.
    # Dynamic axes mean the actual runtime shapes can differ.
    # Using trace_seq ≥ 2 avoids degenerate 1-token traces that sometimes
    # miss broadcasting patterns in the attention mask.
    trace_seq  = args.trace_seq
    if trace_seq < 1:
        raise ValueError("--trace-seq must be >= 1")
    past_seq   = trace_seq        # non-zero so trace captures KV arithmetic

    input_ids  = torch.ones((1, trace_seq), dtype=torch.long, device="cuda")

    flat_past = [
        torch.zeros((1, num_kv_heads, past_seq, head_dim),
                    dtype=torch.float32, device="cuda")
        for _ in range(num_layers * 2)   # alternating key, value
    ]

    # ── Build ONNX IO metadata ────────────────────────────────────────────────
    input_names, output_names = build_io_names(num_layers)
    dynamic_axes              = build_dynamic_axes(num_layers)

    # ── Export ────────────────────────────────────────────────────────────────
    print(f"\nExporting to ONNX → {args.output}")
    print(f"  {len(input_names)} inputs  ({2*num_layers} KV cache tensors + input_ids)")
    print(f"  {len(output_names)} outputs ({2*num_layers} present KV tensors + logits)")

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, *flat_past),
            args.output,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            dynamo=False,           # REQUIRED: new dynamo exporter cannot map dynamic_axes
            verbose=False,          # onto a pytree with 37 leaves — forces legacy tracer
        )

    onnx_size_mb = os.path.getsize(args.output) / 1024**2
    print(f"✓ ONNX export complete: {args.output}  ({onnx_size_mb:.0f} MB)")

    # ── Save metadata for build_engine.py ─────────────────────────────────────
    # build_engine.py needs KV dimensions to construct trtexec shape profiles
    # without having to reload the HF model.
    meta = {
        "num_layers":        num_layers,
        "num_kv_heads":      num_kv_heads,
        "head_dim":          head_dim,
        "trace_seq":         trace_seq,
        "vocab_size":        model.config.vocab_size,
        "input_names":       input_names,
        "output_names":      output_names,
        "kv_cache":          True,
        "logits_last_token": True,   # wrapper already sliced [:, -1:, :]
    }
    meta_path = args.output.replace(".onnx", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"✓ Metadata saved:      {meta_path}")
    print("\nNext: python build_engine.py")


if __name__ == "__main__":
    main()