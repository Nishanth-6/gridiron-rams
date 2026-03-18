#!/usr/bin/env python3
"""
test_model.py — Test suite for fine-tuned Gemma-3-270M Home Assistant model
─────────────────────────────────────────────────────────────────────────────
Matches GemmaTuning.py exactly:
  - Same SYSTEM_PROMPT
  - Same prompt format
  - Model loaded in bfloat16 (matches training dtype)

Usage:
    python3 test_model.py                                          # full suite
    python3 test_model.py --model outputs_ddp/checkpoint-50       # specific checkpoint
    python3 test_model.py --quick                                  # 10 cases only
    python3 test_model.py --cmd "turn on the living room lights"   # single command
    python3 test_model.py --interactive                            # type commands
"""

import re
import json
import time
import argparse
import torch
from dataclasses import dataclass, field
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── Must match GemmaTuning.py exactly ────────────────────────────────────────
DEFAULT_MODEL = "output_model"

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

# ── Test cases ────────────────────────────────────────────────────────────────
@dataclass
class TestCase:
    cmd:           str
    expected_tool: str
    expected_input: dict = field(default_factory=dict)
    note:          str = ""

TESTS = [
    # ── Basic on / off / toggle ───────────────────────────────────────────────
    TestCase("turn on the living room lights",             "HassTurnOn",   {},                          "simple on"),
    TestCase("turn off the kitchen lights",                "HassTurnOff",  {},                          "simple off"),
    TestCase("toggle the hallway light",                   "HassTurnOn",   {},                          "toggle"),
    TestCase("switch on the coffee machine",               "HassTurnOn",   {},                          "switch on"),
    TestCase("switch off the fan",                         "HassTurnOff",  {},                          "switch off"),

    # ── Brightness ────────────────────────────────────────────────────────────
    TestCase("set the bedroom lights to 50%",              "HassLightSet", {"brightness": 50},           "brightness 50%"),
    TestCase("dim the living room to 20 percent",          "HassLightSet", {"brightness": 20},           "brightness 20%"),
    TestCase("set the kitchen lights to full brightness",  "HassLightSet", {"brightness": 100},          "brightness 100%"),
    TestCase("make the office light brighter",             "HassTurnOn",   {},                           "brightness vague"),

    # ── Colors ────────────────────────────────────────────────────────────────
    TestCase("make the living room lights red",            "HassLightSet", {},                            "color red"),
    TestCase("change the bedroom light to blue",           "HassLightSet", {},                            "color blue"),
    TestCase("set the kitchen light to warm white",        "HassLightSet", {},                            "color warm white"),
    TestCase("set the office light to 4000 kelvin",        "HassLightSet", {"temperature": 4000},        "color temp kelvin"),

    # ── Area / domain / device_class ─────────────────────────────────────────-
    TestCase("turn on all the lights in the attic",       "HassTurnOn",   {"area": "attic", "domain": ["light"]}, "area+domain"),
    TestCase("turn off all switches",                     "HassTurnOff",  {"domain": ["switch"]},        "domain only"),
    TestCase("turn off the kitchen blind",                "HassTurnOff",  {"area": "kitchen", "device_class": ["blind"]}, "device_class"),

    # ── Multi-entity ──────────────────────────────────────────────────────────
    TestCase("turn on the living room and kitchen lights", "HassTurnOn",   {},                             "multi-entity"),

    # ── Unsupported ───────────────────────────────────────────────────────────
    TestCase("play some music in the kitchen",             "error",         {},                           "unsupported: music"),
    TestCase("set the thermostat to 72 degrees",           "error",         {},                           "unsupported: thermostat"),
    TestCase("activate the security system",               "error",         {},                           "unsupported: security"),
    TestCase("turn on the TV",                             "error",         {},                           "unsupported: TV"),
    TestCase("set the air purifier to max",                "error",         {},                           "unsupported: purifier"),
]

QUICK_TESTS = [
    TestCase("turn on the living room lights",             "HassTurnOn",   {},                      "simple on"),
    TestCase("turn off the kitchen lights",                "HassTurnOff",  {},                      "simple off"),
    TestCase("toggle the hallway light",                   "HassTurnOn",   {},                      "toggle"),
    TestCase("set the bedroom lights to 50%",              "HassLightSet", {"brightness": 50},      "brightness"),
    TestCase("make the living room lights red",            "HassLightSet", {},                      "color"),
    TestCase("set the office light to 4000 kelvin",        "HassLightSet", {"temperature": 4000},  "temperature"),
    TestCase("switch on the coffee machine",               "HassTurnOn",   {},                      "switch on"),
    TestCase("switch off the fan",                         "HassTurnOff",  {},                      "switch off"),
    TestCase("play some music",                            "error",        {},                      "unsupported"),
    TestCase("set the thermostat to 72 degrees",           "error",        {},                      "unsupported"),
]

# ── JSON extraction ───────────────────────────────────────────────────────────
_RESPONSE_RE = re.compile(r"\[RESPONSE\](.*?)\[\\*RESPONSE\]", re.DOTALL)

def extract_json(raw: str) -> dict:
    if "<end_of_turn>" in raw:
        raw = raw.split("<end_of_turn>", 1)[0]
    if "```" in raw:
        raw = raw.split("```", 1)[0]
    m = _RESPONSE_RE.search(raw)
    if m:
        raw = m.group(1).strip()
    s, e = raw.find("{"), raw.rfind("}") + 1
    if s == -1 or e == 0:
        return {"error": "no_json", "raw": raw[:80]}
    try:
        return json.loads(raw[s:e])
    except json.JSONDecodeError as ex:
        return {"error": "json_parse_error", "detail": str(ex), "raw": raw[:80]}


# ── Scoring ───────────────────────────────────────────────────────────────────
def score(result: dict, tc: TestCase) -> tuple[bool, list[str]]:
    issues = []

    if tc.expected_tool == "error":
        if "error" not in result:
            issues.append(f"expected error, got: {json.dumps(result)[:80]}")
        return len(issues) == 0, issues

    tool_calls = result.get("tool_calls", [])
    if not tool_calls:
        issues.append("missing 'tool_calls' in output")
        return False, issues

    got_tool = tool_calls[0].get("name", "")
    expected_tools = (
        tc.expected_tool if isinstance(tc.expected_tool, (list, tuple)) else [tc.expected_tool]
    )
    if got_tool not in expected_tools:
        issues.append(f"tool: expected={expected_tools}  got={got_tool}")

    got_input = tool_calls[0].get("input", {})
    for key, expected_val in tc.expected_input.items():
        if key not in got_input:
            issues.append(f"missing input.{key}")
        elif expected_val is not None and got_input[key] != expected_val:
            issues.append(f"input.{key}: expected={expected_val}  got={got_input[key]}")

    return len(issues) == 0, issues


# ── Inference — must match GemmaTuning.py prompt format exactly ───────────────
def run_inference(model, tokenizer, cmd: str) -> tuple[str, dict, float]:
    prompt = (
        f"<start_of_turn>user\n"
        f"{SYSTEM_PROMPT}\n{cmd}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(model.device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=64,         # JSON responses are ~30-50 tokens
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    ms = (time.perf_counter() - t0) * 1000
    raw = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()
    return raw, extract_json(raw), ms


# ── Display ───────────────────────────────────────────────────────────────────
def print_result(tc: TestCase, raw: str, result: dict, ms: float, ok: bool, issues: list):
    icon = "✅" if ok else "❌"
    print(f"\n{icon} [{tc.note}]")
    print(f"   Cmd    : {tc.cmd}")
    print(f"   Raw    : {raw}")
    print(f"   Parsed : {json.dumps(result)}")
    print(f"   Latency: {ms:.0f} ms")
    for issue in issues:
        print(f"   ⚠  {issue}")


# ── Batch runner ──────────────────────────────────────────────────────────────
def run_batch(model, tokenizer, tests: list, label: str):
    print("=" * 70)
    print(f"  {label} — {len(tests)} cases")
    print("=" * 70)

    passed   = 0
    total_ms = 0.0
    failures = []

    for tc in tests:
        raw, result, ms = run_inference(model, tokenizer, tc.cmd)
        total_ms += ms
        ok, issues = score(result, tc)
        if ok:
            passed += 1
        else:
            failures.append((tc, issues))
        print_result(tc, raw, result, ms, ok, issues)

    avg_ms = total_ms / len(tests)
    pct    = passed / len(tests) * 100

    print()
    print("=" * 70)
    print(f"  RESULT  : {passed}/{len(tests)} passed ({pct:.0f}%)")
    print(f"  Avg lat : {avg_ms:.0f} ms")

    if failures:
        print(f"\n  FAILURES ({len(failures)}):")
        for tc, issues in failures:
            print(f"    • [{tc.note}]  {tc.cmd}")
            for issue in issues:
                print(f"        ↳ {issue}")

    print("=" * 70)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       default=DEFAULT_MODEL, help="Path to model folder or HF repo ID")
    parser.add_argument("--tokenizer",   default=None,          help="Tokenizer path (defaults to --model; use base model for checkpoints)")
    parser.add_argument("--cmd",         default=None,          help="Single command to test")
    parser.add_argument("--interactive", action="store_true",   help="Interactive mode")
    parser.add_argument("--quick",       action="store_true",   help="10 quick cases only")
    args = parser.parse_args()

    tokenizer_path = args.tokenizer or args.model
    print(f"Loading model    : {args.model}")
    print(f"Loading tokenizer: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load in bfloat16 — model was trained in bf16; reloading as fp16 can cause overflow
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device,
    )
    model.config.use_cache = True
    model.eval()
    
    # Warmup CUDA kernels
    print("Warming up...")
    _dummy = tokenizer("warmup", return_tensors="pt").to(device)
    with torch.inference_mode():
        model.generate(**_dummy, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    print("Ready.")
    print(f"Loaded on {next(model.parameters()).device} | dtype: {next(model.parameters()).dtype}\n")

    # ── Single command ────────────────────────────────────────────────────────
    if args.cmd:
        raw, result, ms = run_inference(model, tokenizer, args.cmd)
        print(f"Command : {args.cmd}")
        print(f"Raw     : {raw}")
        print(f"Parsed  : {json.dumps(result, indent=2)}")
        print(f"Latency : {ms:.0f} ms")
        return

    # ── Interactive ───────────────────────────────────────────────────────────
    if args.interactive:
        print("Interactive — type a command, Ctrl+C to exit\n")
        while True:
            try:
                cmd = input("> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nDone.")
                break
            if not cmd:
                continue
            raw, result, ms = run_inference(model, tokenizer, cmd)
            print(f"Raw    : {raw}")
            print(f"Parsed : {json.dumps(result, indent=2)}")
            print(f"Latency: {ms:.0f} ms\n")
        return

    # ── Batch ─────────────────────────────────────────────────────────────────
    if args.quick:
        run_batch(model, tokenizer, QUICK_TESTS, "QUICK TEST")
    else:
        run_batch(model, tokenizer, TESTS, "FULL TEST SUITE")


if __name__ == "__main__":
    main()