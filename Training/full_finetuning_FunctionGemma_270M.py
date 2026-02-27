# %% [markdown]
# # Full Fine-Tune FunctionGemma-270M — Knowledge Distillation
#
# **Goal**: Distill the knowledge of the larger model (used to generate the
# dataset) into FunctionGemma-270M.  The model learns to map a
# natural-language Home-Assistant command → a JSON action **directly**
# (no tool-calling format, no function declarations).
#
# We do **full fine-tuning** (all parameters), NOT LoRA.
#
# **Speed optimisations applied:**
# - `max_seq_length = 256` (longest sample is ~67 tokens)
# - `packing = True` — packs ~3-4 samples per sequence, ~3-4× throughput
# - Large effective batch size (32 × 2 = 64)
# - `dataloader_num_workers = 4` for async data loading
# - `bf16` mixed precision throughout

# %%
from unsloth import FastLanguageModel
import torch
import os

os.environ["TORCH_DISTRIBUTED_DEBUG"] = "OFF"
max_seq_length = 512  # Longest sample ≈ 67 tokens; 256 leaves headroom for packing

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/functiongemma-270m-it",
    max_seq_length=max_seq_length,
    load_in_4bit=False,
    load_in_8bit=False,
    load_in_16bit=True,      # Full 16-bit weights
    full_finetuning=True,    # <<< Train ALL parameters, not LoRA
    # token = "YOUR_HF_TOKEN",
)

# %% [markdown]
# ### Load the local dataset
# We load from a JSONL file and split 85/15 into train and validation.

# %%
import json
from datasets import load_dataset

# Load from jsonl
dataset = load_dataset("json", data_files="dataset_final2.jsonl", split="train")
dataset = dataset.shuffle(seed=42)
train_size = int(0.85 * len(dataset))
train_ds   = dataset.select(range(train_size))
val_ds     = dataset.select(range(train_size, len(dataset)))

print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
print("Columns       :", train_ds.column_names)
print("\nExample:")
print("  query   :", train_ds[0]["query"])
print("  response:", train_ds[0]["response"])

# %% [markdown]
# ### Format each sample as a plain chat
#
# The template is minimal — no tool declarations, no `<tool_call>` tags.
# We simply teach the model:
#
# ```
# <start_of_turn>user
# {system_prompt}\n{query}<end_of_turn>
# <start_of_turn>model
# {json_response}<end_of_turn>
# ```
#
# This is the "distillation" format: the student (270M) learns the
# input→output mapping produced by the teacher (larger model).

# %%
SYSTEM_PROMPT = """You are a Home Assistant JSON generator.

Your task:
Convert user instructions into valid JSON following the schema below.

STRICT OUTPUT RULES:
- Output ONLY valid JSON.
- Wrap your JSON inside:
  [RESPONSE]
  { ... }
  [\\RESPONSE]
- Do NOT output anything before or after these tags.
- No explanations, no markdown, no code fences, no <think> blocks.
- If a request is clearly invalid return: {"error": "unsupported_command"}

Valid services:
light domain: turn_on, turn_off, toggle
switch domain: on, off

JSON schema:
{
  "actions": [
    {
      "action": "<domain>.<service>",
      "target": {"entity_id": string OR list of strings},
      "data": object (empty if no parameters)
    }
  ]
}

light.turn_on / light.toggle optional fields:
brightness, brightness_pct, rgb_color, color_temp_kelvin, color_name, transition, effect

light.turn_off optional fields: transition, flash
switch.on / switch.off: data must be {}
"""



def format_example(example):
    query    = example["query"]
    response = json.dumps(example["response"])
    text = (
        f"<start_of_turn>user\n"
        f"{SYSTEM_PROMPT}\n{query}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"[RESPONSE]\n{response}\n[\\RESPONSE]<end_of_turn>"
    )
    return {"text": text}


train_dataset = train_ds.map(format_example)
val_dataset   = val_ds.map(format_example)

print(f"Train size: {len(train_dataset)}")
print(f"Val size  : {len(val_dataset)}")
print("\n=== Formatted sample ===")
print(train_dataset[0]["text"])

# %% [markdown]
# ### Training — Full Fine-Tune with SFTTrainer
#
# **Speed-first configuration:**
# - `packing = True` — the killer optimisation.  Samples are ~50-70 tokens
#   but `max_seq_length = 256`, so the trainer packs 3-4 samples per
#   sequence.  This means ~3-4× fewer forward passes for the same data.
# - `per_device_train_batch_size = 32` + `gradient_accumulation_steps = 2`
#   → effective batch 64.  Larger batches = fewer optimizer steps.
# - `dataloader_num_workers = 4` — overlap CPU data prep with GPU compute.
# - `bf16 = True` — fastest dtype on Ampere+ GPUs.
# - `optim = "adamw_8bit"` — half the optimizer memory, same convergence.
# - `num_train_epochs = 3` — 3 passes over ~20 K samples; validation loss
#   monitored to catch over-fitting.
# - `learning_rate = 5e-5` with cosine decay — standard for full FT.

# %%
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=True,
        per_device_train_batch_size = 40,
        gradient_accumulation_steps = 2,
        warmup_ratio=0.05,
        num_train_epochs=3,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_torch_fused",
        bf16=True,
        fp16=False,
        gradient_checkpointing=False,
        dataloader_num_workers=32,
        dataloader_pin_memory=True,
        seed=42,
        output_dir="outputs_full_ft",
        report_to="none",
        ddp_find_unused_parameters = False,
    ),
)

# %% [markdown]
# Mask the prompt tokens so the loss is computed **only** on the model's
# JSON response — the part we actually want it to learn.

# %%
from unsloth.chat_templates import train_on_responses_only

trainer = train_on_responses_only(
    trainer,
    instruction_part="<start_of_turn>user\n",
    response_part="<start_of_turn>model\n",
)

# Quick sanity check — only the response tokens should be visible
labels = trainer.train_dataset[0]["labels"]
decoded = tokenizer.decode(
    [tokenizer.pad_token_id if x == -100 else x for x in labels]
).replace(tokenizer.pad_token, "·")
print("Masked sample (· = ignored):")
print(decoded[:300])

# %% [markdown]
# ### GPU memory check

# %%
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved before training.")

# %% [markdown]
# ### Train!

# %%
trainer_stats = trainer.train()

# %%
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
used_memory_for_training = round(used_memory - start_gpu_memory, 3)
print(f"Training time : {round(trainer_stats.metrics['train_runtime'] / 60, 2)} min")
print(f"Final train loss: {trainer_stats.metrics['train_loss']:.4f}")
print(f"Peak memory     : {used_memory} GB  ({round(used_memory / max_memory * 100, 1)}%)")

# %% [markdown]
# ### Inference — quick smoke test

# %%
FastLanguageModel.for_inference(model)

test_queries = [
    "Turn on the lights in the Kitchen",
    "Set the Bedroom light to 40% brightness",
    "Make the Living Room Light blue",
    "Switch off the Garage Door",
    "Toggle the Office Light",
]

for q in test_queries:
    prompt = (
        f"<start_of_turn>user\n"
        f"{SYSTEM_PROMPT}\n{q}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = model.generate(
        **inputs,
        max_new_tokens=128,
        temperature=0.1,
        top_p=0.95,
    )
    generated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Q: {q}")
    print(f"A: {generated.strip()}\n")

# %% [markdown]
# ### Save the fully fine-tuned model weights
#
# Since this is a **full fine-tune** (not LoRA), we save the merged 16-bit
# weights directly to `output_model/`.

# %%
# ── Save & push ───────────────────────────────────────────────────────────────
os.makedirs("output_model", exist_ok=True)
model.save_pretrained("output_model")
tokenizer.save_pretrained("output_model")
print("Saved to output_model/")

model.push_to_hub("BrembillaNiccolo/functiongemma-270m-ha-full-ft")
tokenizer.push_to_hub("BrembillaNiccolo/functiongemma-270m-ha-full-ft")
print("Pushed to HuggingFace Hub")