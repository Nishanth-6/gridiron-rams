"""
export_onnx.py — Export fine-tuned Gemma to ONNX (FP32)
───────────────────────────────────────────────────────
FP32 is required for correct ONNX logits — BF16 collapses
activations to zero during tracing. TRT handles precision internally.

Usage:
    python export_onnx.py
    python export_onnx.py --model /path/to/hf_model --output model.onnx
"""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import MODEL_DIR, ONNX_PATH, OPT_INPUT_TOKENS


def main():
    ap = argparse.ArgumentParser(description="Export Gemma HF model to ONNX")
    ap.add_argument("--model",  default=MODEL_DIR,  help="HF model path")
    ap.add_argument("--output", default=ONNX_PATH,  help="Output ONNX path")
    args = ap.parse_args()

    print(f"Loading model in FP32: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, device_map="cuda",
    )
    model.eval()

    dummy_input_ids = torch.ones((1, OPT_INPUT_TOKENS), dtype=torch.long, device="cuda")

    print(f"Exporting to ONNX → {args.output}")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input_ids,),
            args.output,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "logits":    {0: "batch", 1: "sequence"},
            },
            verbose=False,
        )

    print(f"✓ ONNX export complete: {args.output}")
    print("Next: python build_engine.py")


if __name__ == "__main__":
    main()