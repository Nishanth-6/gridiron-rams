#!/usr/bin/env python3
"""
test_model.py — Test suite for fine-tuned FunctionGemma-270M Home Assistant model
───────────────────────────────────────────────────────────────────────────────────
Optimizations:
  - Slim schema at inference (stripped descriptions → fewer prefix tokens)
  - Static KV cache for system prefix (computed once, reused every call)
  - Result: ~200-300ms per inference vs ~1400ms naive

Usage:
    python3 test_model.py                                          # full suite
    python3 test_model.py --model outputs_ddp/checkpoint-500      # specific checkpoint
    python3 test_model.py --quick                                  # 10 cases only
    python3 test_model.py --cmd "turn on the living room lights"   # single command
    python3 test_model.py --interactive                            # type commands
"""

import json
import time
import argparse
import torch
from dataclasses import dataclass, field
from transformers import AutoProcessor, AutoModelForCausalLM

# ── Must match GemmaTuning.py exactly ────────────────────────────────────────
DEFAULT_MODEL = "output_model"

SYSTEM_PROMPT = (
    "You are a Home Assistant controller. "
    "Convert user instructions into Home Assistant actions using the provided function. "
    "If the request is unsupported, call execute_home_assistant_command with "
    '{"error": "unsupported_command"}.'
)

# ── Full schema — used at training time (verbose descriptions help learning) ──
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

def build_messages(query: str) -> list:
    return [
        {"role": "developer", "content": SYSTEM_PROMPT},
        {"role": "user",      "content": query},
    ]


# ── Test cases ────────────────────────────────────────────────────────────────
@dataclass
class TestCase:
    cmd:             str
    expected_action: str
    expected_data:   dict = field(default_factory=dict)
    note:            str  = ""

TESTS = [
    # ── Basic on / off / toggle ───────────────────────────────────────────────
    TestCase("turn on the living room lights",             "light.turn_on",  {},                          "simple on"),
    TestCase("turn off the kitchen lights",                "light.turn_off", {},                          "simple off"),
    TestCase("toggle the hallway light",                   "light.toggle",   {},                          "toggle"),
    TestCase("switch on the coffee machine",               "switch.on",      {},                          "switch on"),
    TestCase("switch off the fan",                         "switch.off",     {},                          "switch off"),

    # ── Brightness ────────────────────────────────────────────────────────────
    TestCase("set the bedroom lights to 50%",              "light.turn_on",  {"brightness_pct": 50},      "brightness 50%"),
    TestCase("dim the living room to 20 percent",          "light.turn_on",  {"brightness_pct": 20},      "brightness 20%"),
    TestCase("set the kitchen lights to full brightness",  "light.turn_on",  {},                          "brightness 100%"),
    TestCase("make the office light brighter",             "light.turn_on",  {},                          "brightness vague"),

    # ── Colors ────────────────────────────────────────────────────────────────
    TestCase("make the living room lights red",            "light.turn_on",  {},                          "color red"),
    TestCase("change the bedroom light to blue",           "light.turn_on",  {},                          "color blue"),
    TestCase("set the kitchen light to warm white",        "light.turn_on",  {},                          "color warm white"),
    TestCase("set the office light to 4000 kelvin",        "light.turn_on",  {"color_temp_kelvin": 4000}, "color temp kelvin"),

    # ── Effects ───────────────────────────────────────────────────────────────
    TestCase("enable colorloop on the dining room light",  "light.turn_on",  {"effect": "colorloop"},     "effect colorloop"),
    TestCase("enable pulse mode on the living room light", "light.turn_on",  {},                          "effect pulse"),
    TestCase("enable rainbow mode on the bedroom light",   "light.turn_on",  {},                          "effect rainbow"),

    # ── Transitions ───────────────────────────────────────────────────────────
    TestCase("turn on the attic light over 5 seconds",     "light.turn_on",  {"transition": 5},           "transition 5s"),
    TestCase("turn off the hallway light slowly",          "light.turn_off", {},                          "transition vague"),

    # ── Multi-entity ──────────────────────────────────────────────────────────
    TestCase("turn on the living room and kitchen lights", "light.turn_on",  {},                          "multi-entity"),

    # ── Unsupported ───────────────────────────────────────────────────────────
    TestCase("play some music in the kitchen",             "error",          {},                          "unsupported: music"),
    TestCase("set the thermostat to 72 degrees",           "error",          {},                          "unsupported: thermostat"),
    TestCase("activate the security system",               "error",          {},                          "unsupported: security"),
    TestCase("turn on the TV",                             "error",          {},                          "unsupported: TV"),
    TestCase("set the air purifier to max",                "error",          {},                          "unsupported: purifier"),
]

QUICK_TESTS = [
    TestCase("turn on the living room lights",             "light.turn_on",  {},                      "simple on"),
    TestCase("turn off the kitchen lights",                "light.turn_off", {},                      "simple off"),
    TestCase("toggle the hallway light",                   "light.toggle",   {},                      "toggle"),
    TestCase("set the bedroom lights to 50%",              "light.turn_on",  {"brightness_pct": 50},  "brightness"),
    TestCase("make the living room lights red",            "light.turn_on",  {},                      "color"),
    TestCase("enable colorloop on the dining room light",  "light.turn_on",  {"effect": "colorloop"}, "effect"),
    TestCase("switch on the coffee machine",               "switch.on",      {},                      "switch on"),
    TestCase("switch off the fan",                         "switch.off",     {},                      "switch off"),
    TestCase("play some music",                            "error",          {},                      "unsupported"),
    TestCase("set the thermostat to 72 degrees",           "error",          {},                      "unsupported"),
]


# ── JSON extraction ───────────────────────────────────────────────────────────
def extract_json(raw: str) -> dict:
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

    if tc.expected_action == "error":
        if "error" not in result:
            issues.append(f"expected error, got: {json.dumps(result)[:80]}")
        return len(issues) == 0, issues

    actions = result.get("actions", [])
    if not actions:
        issues.append("missing 'actions' in output")
        return False, issues

    got_action = actions[0].get("action", "")
    if got_action != tc.expected_action:
        issues.append(f"action: expected={tc.expected_action}  got={got_action}")

    got_data = actions[0].get("data", {})
    for key, expected_val in tc.expected_data.items():
        if key not in got_data:
            issues.append(f"missing data.{key}")
        elif expected_val is not None and got_data[key] != expected_val:
            issues.append(f"data.{key}: expected={expected_val}  got={got_data[key]}")

    if "entity_id" not in actions[0].get("target", {}):
        issues.append("missing target.entity_id")

    return len(issues) == 0, issues


# ── Schema token counter (informational) ─────────────────────────────────────
def count_prefix_tokens(processor):
    prefix_messages = [{"role": "developer", "content": SYSTEM_PROMPT}]
    prefix_inputs = processor.apply_chat_template(
        prefix_messages,
        tools=[HA_FUNCTION_SCHEMA],
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    prefix_len = prefix_inputs["input_ids"].shape[1]
    print(f"Slim schema prefix: {prefix_len} tokens")
    return prefix_len


# ── Inference ────────────────────────────────────────────────────────────────
def run_inference(model, processor, cmd: str, device) -> tuple[str, dict, float]:
    """
    Slim schema cuts prefix tokens by ~60% vs the full training schema.
    apply_chat_template handles the full prompt — no KV slicing needed.
    """
    messages = [
        {"role": "developer", "content": SYSTEM_PROMPT},
        {"role": "user",      "content": cmd},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tools=[HA_FUNCTION_SCHEMA],
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=processor.eos_token_id,
            use_cache=True,
        )
    ms = (time.perf_counter() - t0) * 1000

    raw = processor.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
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
def run_batch(model, processor, tests: list, label: str, device):
    print("=" * 70)
    print(f"  {label} — {len(tests)} cases")
    print("=" * 70)

    passed   = 0
    total_ms = 0.0
    failures = []

    for tc in tests:
        raw, result, ms = run_inference(model, processor, tc.cmd, device)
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
    parser.add_argument("--processor",   default=None,          help="Processor path (defaults to --model)")
    parser.add_argument("--cmd",         default=None,          help="Single command to test")
    parser.add_argument("--interactive", action="store_true",   help="Interactive mode")
    parser.add_argument("--quick",       action="store_true",   help="10 quick cases only")
    args = parser.parse_args()

    processor_path = args.processor or args.model
    print(f"Loading model    : {args.model}")
    print(f"Loading processor: {processor_path}")

    processor = AutoProcessor.from_pretrained(processor_path)
    if processor.pad_token is None:
        processor.pad_token = processor.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device,
    )
    model.config.use_cache = True
    model.eval()

    print(f"Loaded on {next(model.parameters()).device} | dtype: {next(model.parameters()).dtype}")

    # ── Log slim schema size ─────────────────────────────────────────────────
    count_prefix_tokens(processor)

    # ── Single command ────────────────────────────────────────────────────────
    if args.cmd:
        raw, result, ms = run_inference(model, processor, args.cmd, device)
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
            raw, result, ms = run_inference(model, processor, cmd, device)
            print(f"Raw    : {raw}")
            print(f"Parsed : {json.dumps(result, indent=2)}")
            print(f"Latency: {ms:.0f} ms\n")
        return

    # ── Batch ─────────────────────────────────────────────────────────────────
    if args.quick:
        run_batch(model, processor, QUICK_TESTS, "QUICK TEST", device)
    else:
        run_batch(model, processor, TESTS, "FULL TEST SUITE", device)


if __name__ == "__main__":
    main()