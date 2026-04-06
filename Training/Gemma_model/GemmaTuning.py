"""
GemmaTuning.py — Full Fine-Tune Gemma-3-270M
─────────────────────────────────────────────
Native HuggingFace Trainer + DDP. No Unsloth.
Optimized for: 2x A100-PCIE-40GB, 80 CPU cores, 502 GB RAM.
  • BF16 (A100 native, more stable than FP16)
  • Batch 64/GPU → effective 128 with no gradient accumulation overhead
  • 24 persistent dataloader workers per GPU
  • DDP bucket 500 MB (fewer sync rounds over PCIe)

Run with:
    torchrun --nproc_per_node=2 GemmaTuning.py

Or single GPU:
    python3 GemmaTuning.py
"""

import os
import json
import numpy as np
import torch
from datasets import Dataset, load_dataset
from typing import cast
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
)

# ── A100 global optimizations ─────────────────────────────────────────────────
# TF32: ~2x speedup on A100 matmul with negligible precision loss
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# Enable SDPA memory-efficient and math backends (no flash_attn installed)
torch.backends.cuda.enable_flash_sdp(False)  # flash_attn not installed
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)
# CPU thread tuning: 80 cores / 2 GPUs = 40 per process; 24 workers → 16 for compute
torch.set_num_threads(16)
torch.set_num_interop_threads(4)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = "google/gemma-3-270m-it"
DATASET_FILE = "dataset_stream_new_model.jsonl"
OUTPUT_DIR = "outputs_ddp"
SAVE_DIR = "output_model"
HF_REPO = "GridRams/gemma-270m-ha-full-ft_new-model_new"
MAX_SEQ_LENGTH = 512  # prompt is now ~15 tokens, plenty of room
TRAIN_RATIO = 0.85
DEBUG_SUBSET = None  # set to None to train on full dataset

# A100-PCIE-40GB + Gemma-270M BF16 + GC: weights≈540MB, optimizer≈1.6GB
# BUT: Gemma vocab=256128 → logits cast to float32 at loss = batch*512*256K*4B
# batch=16 → logits float32 ≈ 8 GB, fits comfortably; grad_accum=4 → eff. batch = 128
PER_DEVICE_BATCH = 16
GRAD_ACCUM_STEPS = 4  # effective batch = 16 * 4 * 2 GPUs = 128
NUM_DATALOADER_WORKERS = 24  # 24/GPU = 48 total; leaves 32 cores for compute + OS

SYSTEM_PROMPT = """You are a Home Assistant tool-call generator.

Return ONLY JSON wrapped in:
[RESPONSE]
{ ... }
[\RESPONSE]

If unsupported or ambiguous, return:
[RESPONSE]
{"error":"unsupported_command"}
[\RESPONSE]

Output exactly ONE tool call.

Tools:
- HassTurnOn input: {name?, area?, floor?, domain?, device_class?}
- HassTurnOff input: {name?, area?, floor?, domain?, device_class?}
- HassLightSet input: {name?, area?, floor?, domain?, color?, temperature?, brightness?}
    - brightness is 0–100
    - temperature is int >= 0
- GetLiveContext input: {}

Schema:
{"tool_calls":[{"name":"<tool>","input":{...}}]}
"""


# ── Helpers ───────────────────────────────────────────────────────────────────
def clean_response(obj):
    """Recursively remove null values from response dicts."""
    if isinstance(obj, dict):
        return {k: clean_response(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [clean_response(i) for i in obj]
    return obj


def is_main_process():
    return int(os.environ.get("RANK", 0)) == 0


# ── Tokenize ──────────────────────────────────────────────────────────────────
def make_tokenize_fn(tokenizer, max_seq_length):
    """
    Tokenize prompt + completion separately to get exact boundary.
    Prompt tokens  → labels = -100      (masked, not trained on)
    Completion     → labels = token id  (trained on)
    Pre-pad to max_seq_length with numpy for fast multiprocess mapping.
    """

    def tokenize(example):
        query = example["query"]
        response = clean_response(example["response"])
        response_str = json.dumps(response)

        user_turn = (
            f"<start_of_turn>user\n"
            f"{SYSTEM_PROMPT}\n{query}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        completion = f"[RESPONSE]\n{response_str}\n[\\RESPONSE]\n<end_of_turn>"

        user_ids = tokenizer.encode(user_turn, add_special_tokens=True)
        completion_ids = tokenizer.encode(completion, add_special_tokens=False) + [tokenizer.eos_token_id]
        input_ids = user_ids + completion_ids

        # Truncate — keep full prompt, trim completion if needed
        if len(input_ids) > max_seq_length:
            max_comp = max_seq_length - len(user_ids)
            if max_comp <= 0:
                user_ids = user_ids[: max_seq_length - 1]
                completion_ids = completion_ids[:1]
            else:
                completion_ids = completion_ids[:max_comp - 1] + [tokenizer.eos_token_id]
            input_ids = user_ids + completion_ids

        prompt_len = len(user_ids)
        seq_len = len(input_ids)
        pad_len = max_seq_length - seq_len
        pad_id = tokenizer.pad_token_id

        labels = [-100] * prompt_len + completion_ids

        return {
            "input_ids": np.array(input_ids + [pad_id] * pad_len, dtype=np.int64),
            "attention_mask": np.array([1] * seq_len + [0] * pad_len, dtype=np.int64),
            "labels": np.array(labels + [-100] * pad_len, dtype=np.int64),
        }

    return tokenize


# ── Sanity check ──────────────────────────────────────────────────────────────
def sanity_check(dataset, tokenizer):
    labels = dataset[0]["labels"].tolist()
    visible = sum(1 for x in labels if x != -100)
    masked = sum(1 for x in labels if x == -100)

    decoded = tokenizer.decode(
        [tokenizer.pad_token_id if x == -100 else x for x in labels]
    ).replace(tokenizer.pad_token, "·")

    print("=" * 60)
    print("SANITY CHECK — · = masked (not trained on)")
    print("Expected: · for prompt, real JSON for response")
    print("=" * 60)
    print(decoded[:600])
    print("=" * 60)
    print(f"Visible tokens (trained on): {visible}")
    print(f"Masked  tokens (ignored)   : {masked}")

    if visible == 0:
        raise RuntimeError(
            "ALL tokens are masked — labels are all -100.\n"
            "Model will learn nothing. Check tokenization logic."
        )
    if visible < 5:
        raise RuntimeError(
            f"Only {visible} visible tokens — masking nearly complete.\n"
            "Check prompt/completion boundary in make_tokenize_fn."
        )
    print("Sanity check PASSED ✅\n")


# ── Smoke test ────────────────────────────────────────────────────────────────
def smoke_test(model, tokenizer):
    test_queries = [
        "turn on the living room lights",
        "set the bedroom lights to 50 percent brightness",
        "make the kitchen lights blue",
        "play some music",
        "set the thermostat to 72 degrees",
    ]
    print("=" * 60)
    print("SMOKE TEST")
    print("=" * 60)
    model.eval()
    for q in test_queries:
        prompt = (
            f"<start_of_turn>user\n"
            f"{SYSTEM_PROMPT}\n{q}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(
            model.device
        )
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        print(f"Q: {q}")
        print(f"A: {generated}")
        print("-" * 60)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = is_main_process()

    if is_main:
        print(f"Loading model  : {MODEL_NAME}")
        print(f"Batch per GPU  : {PER_DEVICE_BATCH}")
        print(f"Effective batch: {PER_DEVICE_BATCH * GRAD_ACCUM_STEPS * 2} (2 GPUs)")
        print(f"CPU workers    : {NUM_DATALOADER_WORKERS} per GPU")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Model ─────────────────────────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,                # load directly in BF16; A100 native support
        device_map={"": local_rank},
        attn_implementation="eager",         # required for Gemma3 training
    )
    model.config.use_cache = False  # required with gradient checkpointing

    # torch.compile: fuses ops, removes Python overhead — major win on A100
    if is_main:
        print("Compiling model with torch.compile...")
    # torch.compile disabled: CUDA graphs use 1.5GB extra and conflict with DDP+GC
    # model = torch.compile(model, mode="reduce-overhead")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = cast(
        Dataset, load_dataset("json", data_files=DATASET_FILE, split="train")
    )
    dataset = dataset.shuffle(seed=42)

    # Debug subset — slice before split
    if DEBUG_SUBSET:
        dataset = dataset.select(range(DEBUG_SUBSET))

    train_size = int(TRAIN_RATIO * len(dataset))
    train_ds = dataset.select(range(train_size))
    val_ds = dataset.select(range(train_size, len(dataset)))

    if is_main:
        print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Tokenize with 40 cores ─────────────────────────────────────────────
    tokenize_fn = make_tokenize_fn(tokenizer, MAX_SEQ_LENGTH)

    train_dataset = train_ds.map(
        tokenize_fn,
        remove_columns=train_ds.column_names,
        num_proc=40,  # half the 80 cores
        desc="Tokenizing train",
    )
    val_dataset = val_ds.map(
        tokenize_fn,
        remove_columns=val_ds.column_names,
        num_proc=40,
        desc="Tokenizing val",
    )

    # Numpy format for sanity check, then torch for training
    train_dataset.set_format("numpy")
    val_dataset.set_format("numpy")

    if is_main:
        sanity_check(train_dataset, tokenizer)

    train_dataset.set_format("torch")
    val_dataset.set_format("torch")

    # ── Training arguments ────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        # Batch
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        # Optimizer — fused AdamW is fastest on CUDA
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adamw_torch_fused",
        # Precision — BF16: A100 native, same throughput as FP16 but more stable
        bf16=True,
        fp16=False,
        tf32=True,  # A100 TF32 for matmul (~2x speedup)
        # Memory
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },  # faster non-reentrant GC
        # Logging & eval
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # Dataloader — 24 persistent workers + prefetch 4 batches ahead per GPU
        dataloader_num_workers=NUM_DATALOADER_WORKERS,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=4,
        dataloader_persistent_workers=True,  # keeps workers alive across epochs (~10s saved/epoch)
        # DDP — 500MB buckets = fewer gradient sync rounds over PCIe (no NVLink on this machine)
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=500,
        ddp_broadcast_buffers=False,  # no buffer params change; skip unnecessary sync
        # Misc
        report_to="none",
        seed=42,
        remove_unused_columns=False,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    if is_main:
        print("Starting training...")
    trainer_stats = trainer.train()

    if is_main:
        print(
            f"Training time   : {round(trainer_stats.metrics['train_runtime'] / 60, 2)} min"
        )
        print(f"Final train loss: {trainer_stats.metrics['train_loss']:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    if is_main:
        os.makedirs(SAVE_DIR, exist_ok=True)
        # Unwrap compiled model before saving
        # In GemmaTuning.py, change the save block to:
        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        raw_model.save_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        print(f"Saved to {SAVE_DIR}/")

        smoke_test(raw_model, tokenizer)

        raw_model.push_to_hub(HF_REPO)
        tokenizer.push_to_hub(HF_REPO)
        print(f"Pushed to {HF_REPO}")


if __name__ == "__main__":
    main()
