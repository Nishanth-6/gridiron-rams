import json
import asyncio
import csv
import re
from typing import Optional, List, Union, Literal
from pydantic import BaseModel, Field, field_validator, ValidationError
from openai import AsyncOpenAI
from typing import Optional
import os
import time


BASE_REPO = "/eagle/UIC-HPC/nbrem"

# ------------------------------------------------------------------
# Pydantic models for validating Home Assistant payload structure
# ------------------------------------------------------------------

EntityID = Union[str, List[str]]

def strict_int(v):
    if isinstance(v, float) and not v.is_integer():
        raise ValueError(f"Must be int, got float {v}")
    if isinstance(v, float):
        return int(v)
    return v

def strict_int_list(v):
    if isinstance(v, list):
        return [strict_int(x) for x in v]
    return v

class LightTurnOnData(BaseModel):
    brightness:          Optional[int]        = Field(None, ge=0,    le=255)
    brightness_pct:      Optional[int]        = Field(None, ge=0,    le=100)
    brightness_step:     Optional[int]        = Field(None, ge=-255, le=255)
    brightness_step_pct: Optional[int]        = Field(None, ge=-100, le=100)
    hs_color:            Optional[List[float]] = Field(None, min_length=2, max_length=2)
    xy_color:            Optional[List[float]] = Field(None, min_length=2, max_length=2)
    rgb_color:           Optional[List[int]]   = Field(None, min_length=3, max_length=3)
    rgbw_color:          Optional[List[int]]   = Field(None, min_length=4, max_length=4)
    rgbww_color:         Optional[List[int]]   = Field(None, min_length=5, max_length=5)
    color_temp_kelvin:   Optional[int]        = None
    color_name:          Optional[str]        = None
    profile:             Optional[str]        = None
    white:               Optional[bool]       = None
    flash:               Optional[Literal["short", "long"]] = None
    effect:              Optional[str]        = None
    transition:          Optional[int]        = Field(None, ge=0)

    @field_validator(
        "brightness", "brightness_pct", "brightness_step",
        "brightness_step_pct", "color_temp_kelvin", "transition",
        mode="before"
    )
    def reject_floats(cls, v):
        return strict_int(v) if v is not None else v

    @field_validator("rgb_color", "rgbw_color", "rgbww_color", mode="before")
    def reject_float_in_int_lists(cls, v):
        return strict_int_list(v) if v is not None else v

    @field_validator("hs_color", "xy_color", mode="before")
    def validate_float_lists(cls, v):
        if v is not None:
            if not all(isinstance(x, (int, float)) for x in v):
                raise ValueError("hs_color/xy_color must contain numbers")
        return v

    @field_validator("color_name", "profile", "effect", mode="before")
    def reject_empty_strings(cls, v):
        if isinstance(v, str) and v.strip() == "":
            raise ValueError("String fields must not be empty")
        return v

    @field_validator("white", mode="before")
    def validate_white(cls, v):
        if v is not None and not isinstance(v, bool):
            raise ValueError(f"white must be bool, got {type(v).__name__}")
        return v


class LightTurnOffData(BaseModel):
    flash:      Optional[Literal["short", "long"]] = None
    transition: Optional[int] = Field(None, ge=0)

    @field_validator("transition", mode="before")
    def reject_floats(cls, v):
        return strict_int(v) if v is not None else v

    @field_validator("flash", mode="before")
    def validate_flash(cls, v):
        if v is not None and v not in ("short", "long"):
            raise ValueError(f"flash must be 'short' or 'long', got '{v}'")
        return v

class SwitchData(BaseModel):
    model_config = {"extra": "forbid"}  # rejects any fields at all


class Target(BaseModel):
    entity_id: EntityID

    @field_validator("entity_id", mode="before")
    def validate_entity(cls, v):
        allowed = ("light.", "switch.")
        if isinstance(v, str):
            if not v.startswith(allowed):
                raise ValueError(f"entity_id must start with 'light.' or 'switch.', got '{v}'")
        elif isinstance(v, list):
            if len(v) == 0:
                raise ValueError("entity_id list must not be empty")
            for e in v:
                if not e.startswith(allowed):
                    raise ValueError(f"All entity_ids must start with 'light.' or 'switch.', got '{e}'")
        else:
            raise ValueError(f"entity_id must be str or list, got {type(v).__name__}")
        return v


class ActionItem(BaseModel):
    action: str
    target: Target
    data: dict

    @field_validator("action", mode="before")
    def validate_action_format(cls, v):
        parts = v.split(".")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"action must be 'domain.service', got '{v}'")
        return v

    @model_validator(mode="after")          # ← called automatically after init
    def validate_nested(self):
        domain, service = self.action.split(".")
        if domain == "light":
            if service in ["turn_on", "toggle"]:
                LightTurnOnData(**self.data)
            elif service == "turn_off":
                LightTurnOffData(**self.data)
            else:
                raise ValueError(f"Unknown light service '{service}'")
        elif domain == "switch":
            if service not in ["on", "off"]:
                raise ValueError(f"Unknown switch service '{service}'")
            SwitchData(**self.data)
        else:
            raise ValueError(f"Unknown domain '{domain}'")
        return self


class ActionsModel(BaseModel):
    actions: List[ActionItem]

# ------------------------------------------------------------------
# Model configuration
# ------------------------------------------------------------------

SYSTEM_PROMPT = """
You are a Home Assistant JSON generator.

Your task:
Convert user instructions into valid JSON following the schema below.

STRICT OUTPUT RULES:
- Output ONLY valid JSON.
- Wrap your JSON inside:
  [RESPONSE]
  { ... }
  [\\RESPONSE]
- Do NOT output anything before or after these tags.
- No explanations.
- No markdown.
- No code fences.
- No <think> blocks.
- If a request is clearly invalid (unknown domain, service, or entity) return:
  {"error": "unsupported_command"}
- If some parameters are missing or optional, omit them instead of returning an error.
- Do not hallucinate entity names. If the entity name is unclear, use a placeholder like "unknown_entity".
- If the request is invalid, return:
  [RESPONSE]
  {"error": "unsupported_command"}
  [\\RESPONSE]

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

Service-specific rules:

light.turn_on / light.toggle optional fields:
- brightness, brightness_pct, brightness_step, brightness_step_pct
- hs_color, xy_color
- rgb_color, rgbw_color, rgbww_color
- color_temp_kelvin, color_name
- profile, white, flash, effect, transition

light.turn_off optional fields:
- transition, flash

switch.on / switch.off:
- data must be {}

Example valid response:

[RESPONSE]
{
  "actions": [
    {
      "action": "light.turn_on",
      "target": {"entity_id": "light.living_room"},
      "data": {"brightness": 255}
    }
  ]
}
[\\RESPONSE]

Example unsupported response:

[RESPONSE]
{"error": "unsupported_command"}
[\\RESPONSE]
"""
MODEL_NAME = "zai-org/GLM-4.7-Flash"
QUEUE_SIZE = 5000

CPU_COUNT = os.cpu_count() or 1
CONCURRENCY = min(256, CPU_COUNT * 4)
INFLIGHT_LIMIT = 128

print(f"Detected CPUs: {CPU_COUNT}")
print(f"Using {CONCURRENCY} workers")
print(f"In-flight request limit: {INFLIGHT_LIMIT}")



# ------------------------------------------------------------------
# Runtime counters and shared state
# ------------------------------------------------------------------

total_processed = 0
start_time = time.time()
metrics_lock = asyncio.Lock()
semaphore = asyncio.Semaphore(INFLIGHT_LIMIT)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def clean_model_output(text: str) -> str:
    # Remove full think blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # Remove stray opening or closing think tags
    text = re.sub(r"</?think>", "", text)
    text = re.sub(r"<tool_call>.*?<tool_call>", "", text, flags=re.DOTALL)

    return text.strip()

def extract_json(text: str) -> Optional[str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)

    # Try tagged extraction first
    matches = re.findall(r"\[RESPONSE\](.*?)\[\\RESPONSE\]", text, flags=re.DOTALL)
    if matches:
        candidate = matches[-1].strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            return candidate

    # Fallback: find first JSON object
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0)

    return None

# ------------------------------------------------------------------
# Clients (Round Robin)
# ------------------------------------------------------------------


clients = [
    AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY"),
    AsyncOpenAI(base_url="http://localhost:8001/v1", api_key="EMPTY"),
]

_client_index = 0
_client_lock = asyncio.Lock()

async def get_client():
    global _client_index
    async with _client_lock:
        client = clients[_client_index]
        _client_index = (_client_index + 1) % len(clients)
        return client

# ------------------------------------------------------------------
# Request execution
# ------------------------------------------------------------------

async def generate_one(phrase: str):
    async with semaphore:
        try:
            client = await get_client()

            response = await client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": phrase}
                ],
            )

            raw_output = response.choices[0].message.content.strip()
            raw_output = clean_model_output(raw_output)

            json_str = extract_json(raw_output)
            if not json_str:
                raise ValueError("No valid JSON found")

            parsed = json.loads(json_str)

            return {
                "query": phrase,
                "response": parsed,
                "error": None,
            }

        except Exception as e:
            return {
                "query": phrase,
                "response": None,
                "error": str(e),
            }

# ------------------------------------------------------------------
# Worker loop
# ------------------------------------------------------------------

async def worker(input_queue: asyncio.Queue, output_queue: asyncio.Queue):
    global total_processed

    while True:
        phrase = await input_queue.get()
        if phrase is None:
            input_queue.task_done()
            break

        result = await generate_one(phrase)
        await output_queue.put(result)

        async with metrics_lock:
            total_processed += 1

        input_queue.task_done()

# ------------------------------------------------------------------
# Basic throughput monitoring
# ------------------------------------------------------------------

async def writer(output_queue: asyncio.Queue, output_path: str):
    print(f"[WRITER] Writing output to {output_path}")

    buffer = []
    written_lines = 0

    with open(output_path, "w", encoding="utf-8") as f:
        while True:
            item = await output_queue.get()

            if item is None:
                # flush remaining
                if buffer:
                    f.write("".join(buffer))
                    f.flush()
                print(f"[WRITER] Finished. Total written: {written_lines}")
                output_queue.task_done()
                break

            buffer.append(json.dumps(item, ensure_ascii=False) + "\n")
            written_lines += 1

            # Flush every 100 lines
            if len(buffer) >= 100:
                f.write("".join(buffer))
                f.flush()
                print(f"[WRITER] Flushed {written_lines} lines")
                buffer.clear()

            output_queue.task_done()

# ------------------------------------------------------------------
# Basic throughput monitoring
# ------------------------------------------------------------------

async def metrics_printer():
    global total_processed

    while True:
        await asyncio.sleep(1)
        elapsed = time.time() - start_time

        async with metrics_lock:
            processed = total_processed

        rps = processed / elapsed if elapsed > 0 else 0
        inflight = INFLIGHT_LIMIT - semaphore._value

        print(
            f"[STATS] Processed: {processed} | "
            f"RPS: {rps:.2f} | "
            f"InFlight: {inflight}"
        )

# ------------------------------------------------------------------
# Main orchestration logic
# ------------------------------------------------------------------

async def process_csv(file_path: str, output_file: str):

    input_queue = asyncio.Queue(maxsize=QUEUE_SIZE)
    output_queue = asyncio.Queue(maxsize=QUEUE_SIZE)

    # Load CSV
    with open(file_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        phrases = [row[0] for row in reader if row]

    print(f"Loaded {len(phrases)} prompts")

    # Start background tasks
    writer_task = asyncio.create_task(writer(output_queue, output_file))
    stats_task = asyncio.create_task(metrics_printer())

    workers = [
        asyncio.create_task(worker(input_queue, output_queue))
        for _ in range(CONCURRENCY)
    ]

    # Feed queue
    for phrase in phrases:
        await input_queue.put(phrase)

    # Signal workers to stop
    for _ in workers:
        await input_queue.put(None)

    await input_queue.join()

    # Stop writer
    await output_queue.put(None)
    await output_queue.join()

    stats_task.cancel()

    await asyncio.gather(*workers)
    await writer_task

# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    csv_file = sys.argv[1]
    output_file = sys.argv[2]

    asyncio.run(process_csv(csv_file, output_file))