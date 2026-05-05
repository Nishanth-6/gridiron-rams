import json
import asyncio
import csv
import re
from typing import Optional, List, Literal, Any
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationError
from openai import AsyncOpenAI
import os
import time


BASE_REPO = "/eagle/UIC-HPC/nbrem"

# ==================================================================
# Pydantic models — one per MCP tool input schema
# (mirrors ha_mcp_tools.json exactly)
# ==================================================================

DEVICE_CLASS_ENUM = Literal[
    "water", "gas", "identify", "restart", "update",
    "outlet", "switch",
    "awning", "blind", "curtain", "damper", "door",
    "garage", "gate", "shade", "shutter", "window",
    "tv", "speaker", "receiver",
]

# ---- shared helpers -----------------------------------------------

def _reject_empty(v: Any) -> Any:
    if isinstance(v, str) and v.strip() == "":
        raise ValueError("String fields must not be empty")
    return v

def _strict_int(v: Any) -> Any:
    """Accept int or whole-number float; reject fractional floats."""
    if isinstance(v, float):
        if not v.is_integer():
            raise ValueError(f"Must be an integer, got float {v}")
        return int(v)
    return v

# ---- HassTurnOn / HassTurnOff (identical schema) ------------------

class _HassTurnInput(BaseModel):
    model_config = {"extra": "forbid"}

    name:         Optional[str]                    = None
    area:         Optional[str]                    = None
    floor:        Optional[str]                    = None
    domain:       Optional[List[str]]              = None
    device_class: Optional[List[DEVICE_CLASS_ENUM]] = None

    @field_validator("name", "area", "floor", mode="before")
    @classmethod
    def no_empty_strings(cls, v):
        return _reject_empty(v) if v is not None else v

    @field_validator("domain", mode="before")
    @classmethod
    def domain_not_empty_list(cls, v):
        if isinstance(v, list) and len(v) == 0:
            raise ValueError("domain list must not be empty")
        return v

    @field_validator("device_class", mode="before")
    @classmethod
    def device_class_not_empty_list(cls, v):
        if isinstance(v, list) and len(v) == 0:
            raise ValueError("device_class list must not be empty")
        return v


class HassTurnOnInput(_HassTurnInput):
    pass

class HassTurnOffInput(_HassTurnInput):
    pass

# ---- HassLightSet ------------------------------------------------

class HassLightSetInput(BaseModel):
    model_config = {"extra": "forbid"}

    name:        Optional[str]       = None
    area:        Optional[str]       = None
    floor:       Optional[str]       = None
    domain:      Optional[List[str]] = None
    color:       Optional[str]       = None
    temperature: Optional[int]       = Field(None, ge=0)
    brightness:  Optional[int]       = Field(None, ge=0, le=100,
                     description="Brightness percentage 0–100")

    @field_validator("name", "area", "floor", "color", mode="before")
    @classmethod
    def no_empty_strings(cls, v):
        return _reject_empty(v) if v is not None else v

    @field_validator("temperature", "brightness", mode="before")
    @classmethod
    def coerce_int(cls, v):
        return _strict_int(v) if v is not None else v

# ---- GetLiveContext (no fields) ----------------------------------

class GetLiveContextInput(BaseModel):
    model_config = {"extra": "forbid"}

# ==================================================================
# Dispatch map: tool name → input validator
# ==================================================================

TOOL_INPUT_VALIDATORS: dict = {
    "HassTurnOn":     HassTurnOnInput,
    "HassTurnOff":    HassTurnOffInput,
    "HassLightSet":   HassLightSetInput,
    "GetLiveContext":  GetLiveContextInput,
}

VALID_TOOL_NAMES = set(TOOL_INPUT_VALIDATORS.keys())

# ==================================================================
# Top-level response model
# ==================================================================

class MCPToolCall(BaseModel):
    name:  str
    input: dict = Field(default_factory=dict)

    @field_validator("name", mode="before")
    @classmethod
    def name_must_be_known(cls, v):
        if v not in VALID_TOOL_NAMES:
            raise ValueError(
                f"Unknown tool '{v}'. Valid tools: {sorted(VALID_TOOL_NAMES)}"
            )
        return v

    @model_validator(mode="after")
    def validate_input_against_schema(self) -> "MCPToolCall":
        validator = TOOL_INPUT_VALIDATORS[self.name]
        try:
            validator(**self.input)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid input for tool '{self.name}': {exc}"
            ) from exc
        return self


class MCPToolCallsModel(BaseModel):
    """
    Top-level wrapper.
    A valid response is either:
      { "tool_calls": [ ... ] }
    or
      { "error": "unsupported_command" }
    """
    tool_calls: Optional[List[MCPToolCall]] = None
    error:      Optional[str]              = None

    @model_validator(mode="after")
    def one_of(self) -> "MCPToolCallsModel":
        has_calls = self.tool_calls is not None
        has_error = self.error is not None
        if not has_calls and not has_error:
            raise ValueError("Response must contain either 'tool_calls' or 'error'")
        if has_calls and has_error:
            raise ValueError("Response must not contain both 'tool_calls' and 'error'")
        if has_calls and len(self.tool_calls) == 0:
            raise ValueError("tool_calls list must not be empty")
        if has_calls and len(self.tool_calls) > 1:
            raise ValueError("Only one tool call per request is allowed")
        return self


# ==================================================================
# System prompt
# ==================================================================

SYSTEM_PROMPT = """
You are a Home Assistant MCP tool-call generator.

Your task:
Convert user instructions into one or more MCP tool calls following the schema below.

STRICT OUTPUT RULES:
- Output ONLY valid JSON.
- Wrap your JSON inside:
  [RESPONSE]
  { ... }
  [\\RESPONSE]
- Do NOT output anything before or after these tags.
- No explanations. No markdown. No code fences. No <think> blocks.
- For unsupported or ambiguous requests, return:
  [RESPONSE]
  {"error": "unsupported_command"}
  [\\RESPONSE]
- Omit optional fields you don't know; never hallucinate values.
- Output exactly ONE tool call per response. Never return more than one item in tool_calls.

─────────────────────────────────────
Available tools
─────────────────────────────────────

HassTurnOn
  Turns on / opens / locks a device.
  input: { name?, area?, floor?, domain?, device_class? }

HassTurnOff
  Turns off / closes / unlocks a device.
  input: { name?, area?, floor?, domain?, device_class? }

HassLightSet
  Sets brightness (0–100) or color of a light.
  input: { name?, area?, floor?, domain?, color?, temperature?, brightness? }
  - brightness is a percentage (0–100), NOT a raw 0–255 value.
  - temperature is an integer >= 0.

GetLiveContext
  Returns the current state of all devices and sensors.
  input: {}

─────────────────────────────────────
device_class allowed values (for HassTurnOn / HassTurnOff):
  water, gas, identify, restart, update, outlet, switch,
  awning, blind, curtain, damper, door, garage, gate,
  shade, shutter, window, tv, speaker, receiver

─────────────────────────────────────
JSON schema:

{
  "tool_calls": [
    {
      "name": "<tool_name>",
      "input": { ... }
    }
  ]
}

Multiple tool calls are allowed in a single response.

─────────────────────────────────────
Examples:

User: "Turn on the kitchen lights"
[RESPONSE]
{"tool_calls": [{"name": "HassTurnOn", "input": {"name": "kitchen lights"}}]}
[\\RESPONSE]

User: "Set the bedroom light to 40% warm white"
[RESPONSE]
{"tool_calls": [{"name": "HassLightSet", "input": {"name": "bedroom light", "brightness": 40, "color": "warm white"}}]}
[\\RESPONSE]

User: "What's the current temperature in the living room?"
[RESPONSE]
{"tool_calls": [{"name": "GetLiveContext", "input": {}}]}
[\\RESPONSE]

User: "Play music on the TV"
[RESPONSE]
{"error": "unsupported_command"}
[\\RESPONSE]
"""

# ==================================================================
# Model / infrastructure configuration
# ==================================================================

MODEL_NAME    = "zai-org/GLM-4.7-Flash"
QUEUE_SIZE    = 5000

CPU_COUNT      = os.cpu_count() or 1
CONCURRENCY    = min(256, CPU_COUNT * 4)
INFLIGHT_LIMIT = 128

print(f"Detected CPUs: {CPU_COUNT}")
print(f"Using {CONCURRENCY} workers")
print(f"In-flight request limit: {INFLIGHT_LIMIT}")

# ==================================================================
# Runtime counters and shared state
# ==================================================================

total_processed = 0
start_time      = time.time()
metrics_lock    = asyncio.Lock()
semaphore       = asyncio.Semaphore(INFLIGHT_LIMIT)

# ==================================================================
# Helpers
# ==================================================================

def clean_model_output(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    return text.strip()


def extract_json(text: str) -> Optional[str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)

    # Prefer tagged block
    matches = re.findall(r"\[RESPONSE\](.*?)\[\\RESPONSE\]", text, flags=re.DOTALL)
    if matches:
        candidate = matches[-1].strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            return candidate

    # Fallback: first JSON object in output
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0)

    return None


def validate_mcp_response(parsed: dict) -> tuple[bool, str]:
    """
    Returns (is_valid, error_message).
    Accepts {"error": "unsupported_command"} as a valid sentinel.
    """
    try:
        MCPToolCallsModel(**parsed)
        return True, ""
    except (ValidationError, Exception) as exc:
        return False, str(exc)

# ==================================================================
# Round-robin clients (one per GPU / vLLM instance)
# ==================================================================

clients = [
    AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY"),
    AsyncOpenAI(base_url="http://localhost:8001/v1", api_key="EMPTY"),
]

_client_index = 0
_client_lock  = asyncio.Lock()


async def get_client() -> AsyncOpenAI:
    global _client_index
    async with _client_lock:
        client = clients[_client_index]
        _client_index = (_client_index + 1) % len(clients)
        return client

# ==================================================================
# Request execution
# ==================================================================

async def generate_one(phrase: str) -> dict:
    async with semaphore:
        try:
            client = await get_client()

            response = await client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": phrase},
                ],
            )

            raw_output = response.choices[0].message.content.strip()
            raw_output = clean_model_output(raw_output)

            json_str = extract_json(raw_output)
            if not json_str:
                raise ValueError("No valid JSON found in model output")

            parsed = json.loads(json_str)

            # Pydantic validation
            is_valid, validation_error = validate_mcp_response(parsed)

            return {
                "query":            phrase,
                "response":         parsed,
                "validation_error": validation_error if not is_valid else None,
                "error":            None,
            }

        except json.JSONDecodeError as exc:
            return {"query": phrase, "response": None,
                    "validation_error": None, "error": f"JSONDecodeError: {exc}"}
        except Exception as exc:
            return {"query": phrase, "response": None,
                    "validation_error": None, "error": str(exc)}

# ==================================================================
# Worker loop
# ==================================================================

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

# ==================================================================
# Writer — buffers and flushes to JSONL
# ==================================================================

async def writer(output_queue: asyncio.Queue, output_path: str):
    print(f"[WRITER] Writing output to {output_path}")

    buffer:        list  = []
    written_lines: int   = 0
    invalid_lines: int   = 0

    with open(output_path, "w", encoding="utf-8") as f:
        while True:
            item = await output_queue.get()

            if item is None:
                if buffer:
                    f.write("".join(buffer))
                    f.flush()
                print(f"[WRITER] Finished. Written: {written_lines}  "
                      f"Invalid: {invalid_lines}")
                output_queue.task_done()
                break

            if item.get("validation_error"):
                invalid_lines += 1

            buffer.append(json.dumps(item, ensure_ascii=False) + "\n")
            written_lines += 1

            if len(buffer) >= 100:
                f.write("".join(buffer))
                f.flush()
                print(f"[WRITER] Flushed {written_lines} lines  "
                      f"(invalid so far: {invalid_lines})")
                buffer.clear()

            output_queue.task_done()

# ==================================================================
# Metrics printer
# ==================================================================

async def metrics_printer():
    global total_processed

    while True:
        await asyncio.sleep(1)
        elapsed = time.time() - start_time

        async with metrics_lock:
            processed = total_processed

        rps      = processed / elapsed if elapsed > 0 else 0
        inflight = INFLIGHT_LIMIT - semaphore._value

        print(
            f"[STATS] Processed: {processed} | "
            f"RPS: {rps:.2f} | "
            f"InFlight: {inflight}"
        )

# ==================================================================
# Main orchestration
# ==================================================================

async def process_csv(file_path: str, output_file: str):
    input_queue  = asyncio.Queue(maxsize=QUEUE_SIZE)
    output_queue = asyncio.Queue(maxsize=QUEUE_SIZE)

    with open(file_path, newline="", encoding="utf-8") as f:
        reader  = csv.reader(f)
        phrases = [row[0] for row in reader if row]

    print(f"Loaded {len(phrases)} prompts")

    writer_task  = asyncio.create_task(writer(output_queue, output_file))
    stats_task   = asyncio.create_task(metrics_printer())

    workers = [
        asyncio.create_task(worker(input_queue, output_queue))
        for _ in range(CONCURRENCY)
    ]

    for phrase in phrases:
        await input_queue.put(phrase)

    for _ in workers:
        await input_queue.put(None)

    await input_queue.join()

    await output_queue.put(None)
    await output_queue.join()

    stats_task.cancel()

    await asyncio.gather(*workers)
    await writer_task


# ==================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python createJSONdataset_multiGPU.py <input.csv> <output.jsonl>")
        sys.exit(1)

    csv_file    = sys.argv[1]
    output_file = sys.argv[2]

    asyncio.run(process_csv(csv_file, output_file))