#!/usr/bin/env python3
"""
test_gemma_trt.py — Fast TRT test suite for Gemma Home Assistant model
─────────────────────────────────────────────────────────────────────────────
Aligned with test_model.py:
  - Same prompt format
  - Same tool_calls schema in scoring
  - Same style test cases

Engine path and prompt config come from config.py.
"""

import json
import time
import argparse
import re
import torch
import tensorrt as trt
from dataclasses import dataclass, field
from transformers import AutoTokenizer
from config import ENGINE_PATH, MODEL_DIR, MAX_OUTPUT_TOKENS_INFERENCE, SYSTEM_PROMPT


@dataclass
class TestCase:
    cmd: str
    expected_tool: str
    expected_input: dict = field(default_factory=dict)
    note: str = ""


TESTS = [
    TestCase("turn on the living room lights", "HassTurnOn", {}, "simple on"),
    TestCase("turn off the kitchen lights", "HassTurnOff", {}, "simple off"),
    TestCase("toggle the hallway light", "HassTurnOn", {}, "toggle"),
    TestCase("switch on the coffee machine", "HassTurnOn", {}, "switch on"),
    TestCase("switch off the fan", "HassTurnOff", {}, "switch off"),
    TestCase("set the bedroom lights to 50%", "HassLightSet", {"brightness": 50}, "brightness 50%"),
    TestCase("dim the living room to 20 percent", "HassLightSet", {"brightness": 20}, "brightness 20%"),
    TestCase("set the kitchen lights to full brightness", "HassLightSet", {"brightness": 100}, "brightness 100%"),
    TestCase("make the office light brighter", "HassTurnOn", {}, "brightness vague"),
    TestCase("make the living room lights red", "HassLightSet", {}, "color red"),
    TestCase("change the bedroom light to blue", "HassLightSet", {}, "color blue"),
    TestCase("set the kitchen light to warm white", "HassLightSet", {}, "color warm white"),
    TestCase("set the office light to 4000 kelvin", "HassLightSet", {"temperature": 4000}, "color temp kelvin"),
    TestCase("turn on all the lights in the attic", "HassTurnOn", {"area": "attic", "domain": ["light"]}, "area+domain"),
    TestCase("turn off all switches", "HassTurnOff", {"domain": ["switch"]}, "domain only"),
    TestCase("turn off the kitchen blind", "HassTurnOff", {"area": "kitchen", "device_class": ["blind"]}, "device_class"),
    TestCase("turn on the living room and kitchen lights", "HassTurnOn", {}, "multi-entity"),
    TestCase("play some music in the kitchen", "error", {}, "unsupported: music"),
    TestCase("set the thermostat to 72 degrees", "error", {}, "unsupported: thermostat"),
    TestCase("activate the security system", "error", {}, "unsupported: security"),
    TestCase("turn on the TV", "error", {}, "unsupported: TV"),
    TestCase("set the air purifier to max", "error", {}, "unsupported: purifier"),
]

QUICK_TESTS = [
    TestCase("turn on the living room lights", "HassTurnOn", {}, "simple on"),
    TestCase("turn off the kitchen lights", "HassTurnOff", {}, "simple off"),
    TestCase("toggle the hallway light", "HassTurnOn", {}, "toggle"),
    TestCase("set the bedroom lights to 50%", "HassLightSet", {"brightness": 50}, "brightness"),
    TestCase("make the living room lights red", "HassLightSet", {}, "color"),
    TestCase("set the office light to 4000 kelvin", "HassLightSet", {"temperature": 4000}, "temperature"),
    TestCase("switch on the coffee machine", "HassTurnOn", {}, "switch on"),
    TestCase("switch off the fan", "HassTurnOff", {}, "switch off"),
    TestCase("play some music", "error", {}, "unsupported"),
    TestCase("set the thermostat to 72 degrees", "error", {}, "unsupported"),
]


class GemmaEngine:
    def __init__(self, engine_path: str, tokenizer):
        self.tokenizer = tokenizer
        self.stream = torch.cuda.Stream()

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        print(f"Loading TRT engine: {engine_path}")
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.n_kv_layers = 0
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if name.startswith("past_key_"):
                self.n_kv_layers += 1

        if self.n_kv_layers > 0:
            kv_shape = self.engine.get_tensor_shape("past_key_0")
            self.num_kv_heads = int(kv_shape[1])
            self.head_dim = int(kv_shape[3])
            logits_shape = self.engine.get_tensor_shape("logits")
            self.vocab_size = int(logits_shape[-1])
            self._kv_dummy = torch.zeros(1, dtype=torch.float32, device="cuda")
            print(
                f"✓ KV-cache engine: {self.n_kv_layers} layers, "
                f"kv_heads={self.num_kv_heads}, head_dim={self.head_dim}, vocab={self.vocab_size}"
            )
        else:
            self.input_name = self.output_name = None
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.input_name = name
                else:
                    self.output_name = name
            shape = self.engine.get_tensor_shape(self.output_name)
            self.vocab_size = int(shape[-1])
            print(
                f"✓ Legacy engine  input='{self.input_name}'  output='{self.output_name}'  "
                f"vocab_size={self.vocab_size}"
            )

    def _forward_legacy(self, ids_gpu: torch.Tensor) -> torch.Tensor:
        seq_len = ids_gpu.shape[1]
        logits_gpu = torch.empty((1, seq_len, self.vocab_size), dtype=torch.float32, device="cuda")
        self.context.set_input_shape(self.input_name, (1, seq_len))
        self.context.set_tensor_address(self.input_name, ids_gpu.data_ptr())
        self.context.set_tensor_address(self.output_name, logits_gpu.data_ptr())
        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return logits_gpu

    def _forward_kv(self, input_ids: torch.Tensor, past_kv: list[torch.Tensor]):
        seq_len = input_ids.shape[1]
        past_len = past_kv[0].shape[2]
        present_len = past_len + seq_len

        self.context.set_input_shape("input_ids", (1, seq_len))
        self.context.set_tensor_address("input_ids", input_ids.data_ptr())

        dummy_addr = self._kv_dummy.data_ptr()
        for i in range(self.n_kv_layers):
            k, v = past_kv[i * 2], past_kv[i * 2 + 1]
            self.context.set_input_shape(f"past_key_{i}", tuple(k.shape))
            self.context.set_input_shape(f"past_value_{i}", tuple(v.shape))
            self.context.set_tensor_address(f"past_key_{i}", k.data_ptr() or dummy_addr)
            self.context.set_tensor_address(f"past_value_{i}", v.data_ptr() or dummy_addr)

        logits = torch.empty((1, 1, self.vocab_size), dtype=torch.float32, device="cuda")
        self.context.set_tensor_address("logits", logits.data_ptr())

        present_kv = []
        for i in range(self.n_kv_layers):
            pk = torch.empty((1, self.num_kv_heads, present_len, self.head_dim), dtype=torch.float32, device="cuda")
            pv = torch.empty((1, self.num_kv_heads, present_len, self.head_dim), dtype=torch.float32, device="cuda")
            self.context.set_tensor_address(f"present_key_{i}", pk.data_ptr())
            self.context.set_tensor_address(f"present_value_{i}", pv.data_ptr())
            present_kv.extend([pk, pv])

        ok = self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TRT execute_async_v3 returned False")
        self.stream.synchronize()
        return logits, present_kv

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = MAX_OUTPUT_TOKENS_INFERENCE) -> torch.Tensor:
        eos_id = self.tokenizer.eos_token_id

        if self.n_kv_layers == 0:
            current = input_ids.to(dtype=torch.int64, device="cuda")
            generated = []
            for _ in range(max_new_tokens):
                logits = self._forward_legacy(current)
                next_tok = int(logits[0, -1, :].argmax())
                generated.append(next_tok)
                current = torch.cat([current, torch.tensor([[next_tok]], dtype=torch.int64, device="cuda")], dim=1)
                if eos_id is not None and next_tok == eos_id:
                    break
            return current.cpu()

        # Fast KV path: full-prompt prefill on first call, then token-by-token decode.
        ids = input_ids.to(dtype=torch.int64, device="cuda")
        past_kv = [
            torch.empty((1, self.num_kv_heads, 0, self.head_dim), dtype=torch.float32, device="cuda")
            for _ in range(self.n_kv_layers * 2)
        ]

        generated = []
        current_ids = ids
        for _ in range(max_new_tokens):
            logits, past_kv = self._forward_kv(current_ids, past_kv)
            next_tok = int(logits[0, -1, :].argmax())
            generated.append(next_tok)
            if eos_id is not None and next_tok == eos_id:
                break
            current_ids = torch.tensor([[next_tok]], dtype=torch.int64, device="cuda")

        gen_t = torch.tensor([generated], dtype=torch.int64)
        return torch.cat([input_ids.cpu(), gen_t], dim=1)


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


def score(result: dict, tc: TestCase):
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
    if got_tool != tc.expected_tool:
        issues.append(f"tool: expected={tc.expected_tool}  got={got_tool}")

    got_input = tool_calls[0].get("input", {})
    for key, expected_val in tc.expected_input.items():
        if key not in got_input:
            issues.append(f"missing input.{key}")
        elif expected_val is not None and got_input[key] != expected_val:
            issues.append(f"input.{key}: expected={expected_val}  got={got_input[key]}")

    return len(issues) == 0, issues


def run_inference(engine, tokenizer, cmd):
    prompt = (
        f"<start_of_turn>user\n{SYSTEM_PROMPT}\n{cmd}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = inputs["input_ids"]
    t0 = time.perf_counter()
    output = engine.generate(input_ids, max_new_tokens=64)
    ms = (time.perf_counter() - t0) * 1000
    new_toks = output[0][input_ids.shape[1]:]
    raw = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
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
        if ok:
            passed += 1
        else:
            failures.append((tc, issues))
        print_result(tc, raw, result, ms, ok, issues)

    print()
    print("=" * 70)
    print(f"  RESULT  : {passed}/{len(tests)} passed ({passed/len(tests)*100:.0f}%)")
    print(f"  Avg lat : {total_ms/len(tests):.0f} ms")
    if failures:
        print(f"\n  FAILURES ({len(failures)}):")
        for tc, issues in failures:
            print(f"    • [{tc.note}]  {tc.cmd}")
            for issue in issues:
                print(f"        ↳ {issue}")
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=ENGINE_PATH)
    ap.add_argument("--tokenizer", default=MODEL_DIR)
    ap.add_argument("--cmd", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    engine = GemmaEngine(args.engine, tokenizer)

    print("Warming up...")
    run_inference(engine, tokenizer, "warmup")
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
                print("\nDone.")
                break
            if not cmd:
                continue
            raw, result, ms = run_inference(engine, tokenizer, cmd)
            print(f"Raw    : {raw}")
            print(f"Parsed : {json.dumps(result, indent=2)}")
            print(f"Latency: {ms:.0f} ms\n")
        return

    tests = QUICK_TESTS if args.quick else TESTS
    run_batch(engine, tokenizer, tests, "QUICK TEST (TRT)" if args.quick else "FULL TEST SUITE (TRT)")


if __name__ == "__main__":
    main()
