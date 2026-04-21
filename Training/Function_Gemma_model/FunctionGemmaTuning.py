"""
GemmaTuning.py — Full Fine-Tune FunctionGemma-270M
───────────────────────────────────────────────────
Uses FunctionGemma's native function-calling format:
  - AutoProcessor + apply_chat_template with tool schema
  - Developer system message activates the model's function-calling logic
  - Model learns to output its native <start_function_call> format
  - No custom delimiters — uses the same format the model was pretrained on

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
    AutoProcessor,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
)

# ── A100 global optimizations ─────────────────────────────────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32        = True
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)
torch.set_num_threads(16)
torch.set_num_interop_threads(4)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME     = "google/functiongemma-270m-it"
DATASET_FILE   = "dataset_final_final.jsonl"
OUTPUT_DIR     = "outputs_ddp"
SAVE_DIR       = "output_model"
HF_REPO        = "BrembillaNiccolo/functiongemma-270m-ha-full-ft_new"
MAX_SEQ_LENGTH = 512
TRAIN_RATIO    = 0.9
DEBUG_SUBSET   = None        # set to an int (e.g. 5000) for a debug run

PER_DEVICE_BATCH       = 16
GRAD_ACCUM_STEPS       = 4   # effective batch = 16 * 4 * 2 GPUs = 128
NUM_DATALOADER_WORKERS = 24

# ── System prompt — "developer" role activates function-calling logic ─────────
SYSTEM_PROMPT = (
    "You are a Home Assistant controller. "
    "Convert user instructions into Home Assistant actions using the provided function. "
    "If the request is unsupported, call execute_home_assistant_command with "
    '{"error": "unsupported_command"}.'
)

# ── HA function schema — tells the model what it can call ─────────────────────
HA_FUNCTION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "execute_home_assistant_command",
        "description": (
            "Execute one or more Home Assistant actions. "
            "Supported domains: light (turn_on, turn_off, toggle), switch (on, off). "
            "Return {\"error\": \"unsupported_command\"} for anything outside these domains."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "description": "List of HA actions to execute",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "description": "Domain.service, e.g. light.turn_on, switch.off",
                            },
                            "target": {
                                "type": "object",
                                "properties": {
                                    "entity_id": {
                                        "type": "string",
                                        "description": "Entity ID, e.g. light.living_room",
                                    }
                                },
                                "required": ["entity_id"],
                            },
                            "data": {
                                "type": "object",
                                "description": (
                                    "Optional service data. "
                                    "light.turn_on: brightness_pct, rgb_color, color_temp_kelvin, effect, transition. "
                                    "light.turn_off: transition. "
                                    "switch.*: must be empty {}."
                                ),
                            },
                        },
                        "required": ["action", "target", "data"],
                    },
                }
            },
            "required": ["actions"],
        },
    },
}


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


def build_messages(query: str) -> list:
    """Build the message list for apply_chat_template."""
    return [
        {"role": "developer", "content": SYSTEM_PROMPT},
        {"role": "user",      "content": query},
    ]


# ── Tokenize ──────────────────────────────────────────────────────────────────
def make_tokenize_fn(processor, max_seq_length):
    """
    Use apply_chat_template to format the prompt — this is FunctionGemma's
    native format and the key reason to use this model over base Gemma.

    Prompt tokens  → labels = -100      (masked, not trained on)
    Completion     → labels = token id  (trained on)

    The completion is the raw JSON response followed by EOS, exactly matching
    the format the model would produce at inference time.
    """
    def tokenize(example):
        query        = example["query"]
        response     = clean_response(example["response"])
        response_str = json.dumps(response)

        # Build prompt using native chat template + tool schema
        messages  = build_messages(query)
        user_ids  = processor.apply_chat_template(
            messages,
            tools=[HA_FUNCTION_SCHEMA],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors=None,          # plain Python list of ints
        )

        # Completion: raw JSON + EOS so the model learns when to stop
        completion_ids = processor.encode(response_str, add_special_tokens=False)
        completion_ids = completion_ids + [processor.eos_token_id]

        input_ids = user_ids + completion_ids

        # Truncate — keep full prompt, trim completion if needed
        if len(input_ids) > max_seq_length:
            max_comp = max_seq_length - len(user_ids)
            if max_comp <= 0:
                user_ids       = user_ids[:max_seq_length - 1]
                completion_ids = [processor.eos_token_id]
            else:
                completion_ids = completion_ids[:max_comp]
            input_ids = user_ids + completion_ids

        prompt_len = len(user_ids)
        seq_len    = len(input_ids)
        pad_len    = max_seq_length - seq_len
        pad_id     = processor.pad_token_id

        labels = [-100] * prompt_len + completion_ids

        return {
            "input_ids":      np.array(input_ids + [pad_id] * pad_len, dtype=np.int64),
            "attention_mask": np.array([1] * seq_len + [0] * pad_len,  dtype=np.int64),
            "labels":         np.array(labels    + [-100]   * pad_len, dtype=np.int64),
        }

    return tokenize


# ── Sanity check ──────────────────────────────────────────────────────────────
def sanity_check(dataset, processor):
    labels  = dataset[0]["labels"].tolist()
    visible = sum(1 for x in labels if x != -100)
    masked  = sum(1 for x in labels if x == -100)

    decoded = processor.decode(
        [processor.pad_token_id if x == -100 else x for x in labels]
    ).replace(processor.pad_token, "·")

    print("=" * 60)
    print("SANITY CHECK — · = masked (not trained on)")
    print("Expected: · for prompt, real JSON for response")
    print("=" * 60)
    print(decoded[:800])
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
def smoke_test(model, processor):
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
        messages = build_messages(q)
        inputs   = processor.apply_chat_template(
            messages,
            tools=[HA_FUNCTION_SCHEMA],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=processor.eos_token_id,
            )
        generated = processor.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        print(f"Q: {q}")
        print(f"A: {generated}")
        print("-" * 60)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main    = is_main_process()

    if is_main:
        print(f"Loading model  : {MODEL_NAME}")
        print(f"Batch per GPU  : {PER_DEVICE_BATCH}")
        print(f"Effective batch: {PER_DEVICE_BATCH * GRAD_ACCUM_STEPS * 2} (2 GPUs)")
        print(f"CPU workers    : {NUM_DATALOADER_WORKERS} per GPU")

    # ── Processor — required for apply_chat_template with tool schemas ─────────
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    if processor.pad_token is None:
        processor.pad_token = processor.eos_token

    # ── Model ─────────────────────────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map={"": local_rank},
        attn_implementation="eager",         # required for Gemma3 training
    )
    model.config.use_cache = False           # required with gradient checkpointing

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = cast(
        Dataset,
        load_dataset("json", data_files=DATASET_FILE, split="train")
    )
    dataset = dataset.shuffle(seed=42)

    if DEBUG_SUBSET:
        dataset = dataset.select(range(DEBUG_SUBSET))

    train_size = int(TRAIN_RATIO * len(dataset))
    train_ds   = dataset.select(range(train_size))
    val_ds     = dataset.select(range(train_size, len(dataset)))

    if is_main:
        print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Tokenize with 40 cores ────────────────────────────────────────────────
    tokenize_fn = make_tokenize_fn(processor, MAX_SEQ_LENGTH)

    train_dataset = train_ds.map(
        tokenize_fn,
        remove_columns=train_ds.column_names,
        num_proc=40,
        desc="Tokenizing train",
    )
    val_dataset = val_ds.map(
        tokenize_fn,
        remove_columns=val_ds.column_names,
        num_proc=40,
        desc="Tokenizing val",
    )

    train_dataset.set_format("numpy")
    val_dataset.set_format("numpy")

    if is_main:
        sanity_check(train_dataset, processor)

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

        # Optimizer
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adamw_torch_fused",

        # Precision
        bf16=True,
        fp16=False,
        tf32=True,

        # Memory
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # Logging & eval
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Dataloader
        dataloader_num_workers=NUM_DATALOADER_WORKERS,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=4,
        dataloader_persistent_workers=True,

        # DDP
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=500,
        ddp_broadcast_buffers=False,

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
        print(f"Training time   : {round(trainer_stats.metrics['train_runtime'] / 60, 2)} min")
        print(f"Final train loss: {trainer_stats.metrics['train_loss']:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    if is_main:
        os.makedirs(SAVE_DIR, exist_ok=True)
        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        raw_model.save_pretrained(SAVE_DIR)
        processor.save_pretrained(SAVE_DIR)
        print(f"Saved to {SAVE_DIR}/")

        smoke_test(raw_model, processor)

        raw_model.push_to_hub(HF_REPO)
        processor.push_to_hub(HF_REPO)
        print(f"Pushed to {HF_REPO}")


if __name__ == "__main__":
    main()