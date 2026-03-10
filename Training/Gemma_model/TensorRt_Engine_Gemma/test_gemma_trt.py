#!/usr/bin/env python3
"""
test_gemma_trt.py — Test suite for TRT engine (TRT 10.x API)
─────────────────────────────────────────────────────────────
Usage:
    python test_gemma_trt.py                                          # full suite
    python test_gemma_trt.py --quick                                  # 10 cases only
    python test_gemma_trt.py --cmd "turn on the living room lights"   # single command
    python test_gemma_trt.py --interactive                            # type commands
    python test_gemma_trt.py --engine path/to/engine                  # custom engine
"""
import os
import re
import json
import time
import argparse
import torch
import tensorrt as trt
from dataclasses import dataclass, field
from transformers import AutoTokenizer
from config import ENGINE_PATH, MODEL_DIR, MAX_OUTPUT_TOKENS_INFERENCE, SYSTEM_PROMPT

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ── Test cases ────────────────────────────────────────────────────────────────
@dataclass
class TestCase:
    cmd:             str
    expected_action: str
    expected_data:   dict = field(default_factory=dict)
    note:            str  = ""

TESTS = [
    TestCase("turn on the living room lights",             "light.turn_on",  {},                          "simple on"),
    TestCase("turn off the kitchen lights",                "light.turn_off", {},                          "simple off"),
    TestCase("toggle the hallway light",                   "light.toggle",   {},                          "toggle"),
    TestCase("switch on the coffee machine",               "switch.on",      {},                          "switch on"),
    TestCase("switch off the fan",                         "switch.off",     {},                          "switch off"),
    TestCase("set the bedroom lights to 50%",              "light.turn_on",  {"brightness_pct": 50},      "brightness 50%"),
    TestCase("dim the living room to 20 percent",          "light.turn_on",  {"brightness_pct": 20},      "brightness 20%"),
    TestCase("set the kitchen lights to full brightness",  "light.turn_on",  {},                          "brightness 100%"),
    TestCase("make the office light brighter",             "light.turn_on",  {},                          "brightness vague"),
    TestCase("make the living room lights red",            "light.turn_on",  {},                          "color red"),
    TestCase("change the bedroom light to blue",           "light.turn_on",  {},                          "color blue"),
    TestCase("set the kitchen light to warm white",        "light.turn_on",  {},                          "color warm white"),
    TestCase("set the office light to 4000 kelvin",        "light.turn_on",  {"color_temp_kelvin": 4000}, "color temp kelvin"),
    TestCase("enable colorloop on the dining room light",  "light.turn_on",  {"effect": "colorloop"},     "effect colorloop"),
    TestCase("enable pulse mode on the living room light", "light.turn_on",  {},                          "effect pulse"),
    TestCase("enable rainbow mode on the bedroom light",   "light.turn_on",  {},                          "effect rainbow"),
    TestCase("turn on the attic light over 5 seconds",     "light.turn_on",  {"transition": 5},           "transition 5s"),
    TestCase("turn off the hallway light slowly",          "light.turn_off", {},                          "transition vague"),
    TestCase("turn on the living room and kitchen lights", "light.turn_on",  {},                          "multi-entity"),
    TestCase("play some music in the kitchen",             "error",          {},                          "unsupported: music"),
    TestCase("set the thermostat to 72 degrees",           "error",          {},                          "unsupported: thermostat"),
    TestCase("activate the security system",               "error",          {},                          "unsupported: security"),
    TestCase("turn on the TV",                             "error",          {},                          "unsupported: TV"),
    TestCase("set the air purifier to max",                "error",          {},                          "unsupported: purifier"),
]

QUICK_TESTS = [
    TestCase("turn on the living room lights",            "light.turn_on",  {},                      "simple on"),
    TestCase("turn off the kitchen lights",               "light.turn_off", {},                      "simple off"),
    TestCase("toggle the hallway light",                  "light.toggle",   {},                      "toggle"),
    TestCase("set the bedroom lights to 50%",             "light.turn_on",  {"brightness_pct": 50},  "brightness"),
    TestCase("make the living room lights red",           "light.turn_on",  {},                      "color"),
    TestCase("enable colorloop on the dining room light", "light.turn_on",  {"effect": "colorloop"}, "effect"),
    TestCase("switch on the coffee machine",              "switch.on",      {},                      "switch on"),
    TestCase("switch off the fan",                        "switch.off",     {},                      "switch off"),
    TestCase("play some music",                           "error",          {},                      "unsupported"),
    TestCase("set the thermostat to 72 degrees",          "error",          {},                      "unsupported"),
]


# ── TRT Engine (TRT 10.x execute_async_v3 API) ───────────────────────────────
class GemmaEngine:
    def __init__(self, engine_path: str, tokenizer):
        self.tokenizer = tokenizer
        self.stream    = torch.cuda.Stream()

        logger  = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        print(f"Loading TRT engine: {engine_path}")
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.input_name  = None
        self.output_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

        assert self.input_name and self.output_name, "Engine must have exactly 1 input and 1 output"

        shape = self.engine.get_tensor_shape(self.output_name)
        self.vocab_size = int(shape[-1])
        assert self.vocab_size > 0, f"vocab_size={self.vocab_size} — output dim must be static"

        print(f"✓ Engine ready  input='{self.input_name}'  "
              f"output='{self.output_name}'  vocab_size={self.vocab_size}")

    def _forward(self, ids_gpu: torch.Tensor) -> torch.Tensor:
        seq_len    = ids_gpu.shape[1]
        logits_gpu = torch.empty(
            (1, seq_len, self.vocab_size), dtype=torch.float32, device="cuda"
        )
        self.context.set_input_shape(self.input_name, (1, seq_len))
        self.context.set_tensor_address(self.input_name,  ids_gpu.data_ptr())
        self.context.set_tensor_address(self.output_name, logits_gpu.data_ptr())
        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return logits_gpu

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = MAX_OUTPUT_TOKENS_INFERENCE) -> torch.Tensor:
        eos_id  = self.tokenizer.eos_token_id
        current = input_ids.to(dtype=torch.int64, device="cuda")
        for _ in range(max_new_tokens):
            logits   = self._forward(current)
            next_tok = int(logits[0, -1, :].argmax())
            current  = torch.cat(
                [current, torch.tensor([[next_tok]], dtype=torch.int64, device="cuda")],
                dim=1,
            )
            if next_tok == eos_id:
                break
        return current.cpu()


# ── JSON extraction ───────────────────────────────────────────────────────────
_RESPONSE_RE = re.compile(r"\[RESPONSE\](.*?)\[\\*RESPONSE\]", re.DOTALL)

def extract_json(raw: str) -> dict:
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


# ── Inference / display / batch ───────────────────────────────────────────────
def run_inference(engine, tokenizer, cmd):
    prompt = (
        f"<start_of_turn>user\n{SYSTEM_PROMPT}\n{cmd}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    inputs    = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = inputs["input_ids"]
    t0        = time.perf_counter()
    output    = engine.generate(input_ids)
    ms        = (time.perf_counter() - t0) * 1000
    new_toks  = output[0][input_ids.shape[1]:]
    raw       = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
    return raw, extract_json(raw), ms


def print_result(tc, raw, result, ms, ok, issues):
    print(f"\n{'✅' if ok else '❌'} [{tc.note}]")
    print(f"   Cmd    : {tc.cmd}")
    print(f"   Raw    : {raw}")
    print(f"   Parsed : {json.dumps(result)}")
    print(f"   Latency: {ms:.0f} ms")
    for issue in issues:
        print(f"   ⚠  {issue}")


def run_batch(engine, tokenizer, tests, label):
    print("=" * 70)
    print(f"  {label} — {len(tests)} cases")
    print("=" * 70)
    passed, total_ms, failures = 0, 0.0, []
    for tc in tests:
        raw, result, ms = run_inference(engine, tokenizer, tc.cmd)
        total_ms += ms
        ok, issues = score(result, tc)
        if ok: passed += 1
        else:  failures.append((tc, issues))
        print_result(tc, raw, result, ms, ok, issues)
    print()
    print("=" * 70)
    print(f"  RESULT  : {passed}/{len(tests)} passed ({passed/len(tests)*100:.0f}%)")
    print(f"  Avg lat : {total_ms/len(tests):.0f} ms")
    if failures:
        print(f"\n  FAILURES ({len(failures)}):")
        for tc, issues in failures:
            print(f"    • [{tc.note}]  {tc.cmd}")
            for i in issues: print(f"        ↳ {i}")
    print("=" * 70)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine",      default=ENGINE_PATH)
    ap.add_argument("--tokenizer",   default=MODEL_DIR)
    ap.add_argument("--cmd",         default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--quick",       action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    engine = GemmaEngine(args.engine, tokenizer)

    print("Warming up...")
    _d = tokenizer("warmup", return_tensors="pt")
    engine.generate(_d["input_ids"], max_new_tokens=4)
    print("Ready.\n")

    if args.cmd:
        raw, result, ms = run_inference(engine, tokenizer, args.cmd)
        print(f"Command : {args.cmd}")
        print(f"Raw     : {raw}")
        print(f"Parsed  : {json.dumps(result, indent=2)}")
        print(f"Latency : {ms:.0f} ms")
        return

    if args.interactive:
        print("Interactive — Ctrl+C to exit\n")
        while True:
            try:
                cmd = input("> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nDone."); break
            if not cmd: continue
            raw, result, ms = run_inference(engine, tokenizer, cmd)
            print(f"Raw    : {raw}")
            print(f"Parsed : {json.dumps(result, indent=2)}")
            print(f"Latency: {ms:.0f} ms\n")
        return

    tests = QUICK_TESTS if args.quick else TESTS
    run_batch(engine, tokenizer, tests,
              "QUICK TEST (TRT)" if args.quick else "FULL TEST SUITE (TRT)")


if __name__ == "__main__":
    main()
