"""
test_serve.py — Test suite for the Gemma TRT OpenAI-compatible server
──────────────────────────────────────────────────────────────────────
Requires serve.py to be running first:
    python serve.py

Usage:
    python test_serve.py                                              # full suite
    python test_serve.py --quick                                      # 10 cases only
    python test_serve.py --cmd "turn on the living room lights"       # single command
    python test_serve.py --interactive                                # type commands
    python test_serve.py --url http://<thor-ip>:8000                  # remote server
"""

import argparse
import importlib.util
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import requests


def _load_shared_config():
    shared_path = (
        Path(__file__).resolve().parents[1] / "pipeline" / "engines" / "config.py"
    )
    spec = importlib.util.spec_from_file_location("shared_engine_config", shared_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SHARED_CONFIG = _load_shared_config()

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_URL = f"http://localhost:{SHARED_CONFIG.GEMMA_SERVER_PORT}"
MODEL_NAME = SHARED_CONFIG.GEMMA_MODEL_NAME


# ── Test cases (same as test_gemma_trt.py) ────────────────────────────────────
@dataclass
class TestCase:
    cmd: str
    expected_tool: str
    expected_input: dict = field(default_factory=dict)
    note: str = ""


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



# ── HTTP helpers ──────────────────────────────────────────────────────────────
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


def call_server(base_url: str, cmd: str) -> tuple[str, dict, float]:
    """POST to /v1/chat/completions, return (raw_text, parsed_json, latency_ms)."""
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": cmd}],
            },
            timeout=60,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        print(f"\n[ERROR] Cannot connect to {base_url}")
        print("        Is the server running?  →  python serve.py")
        raise SystemExit(1)
    except requests.exceptions.HTTPError as e:
        print(f"\n[ERROR] Server returned {resp.status_code}: {resp.text[:200]}")
        raise SystemExit(1)

    ms = (time.perf_counter() - t0) * 1000
    data = resp.json()

    # Server latency from x_latency_ms field if available
    server_ms = data.get("x_latency_ms", ms)

    raw = data["choices"][0]["message"]["content"]
    parsed = extract_json(raw)

    # Also check tool_calls from the response if present
    tool_calls = data["choices"][0]["message"].get("tool_calls")
    if tool_calls and "error" in parsed:
        # Server parsed it correctly even if our local extract_json failed
        parsed = {
            "tool_calls": [
                {
                    "name": tc["function"]["name"],
                    "input": json.loads(tc["function"]["arguments"]),
                }
                for tc in tool_calls
            ]
        }

    return raw, parsed, server_ms


# ── Scoring (same logic as test_gemma_trt.py) ─────────────────────────────────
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
    if got_tool != tc.expected_tool:
        issues.append(f"tool: expected={tc.expected_tool}  got={got_tool}")

    got_input = tool_calls[0].get("input", {})
    for key, expected_val in tc.expected_input.items():
        if key not in got_input:
            issues.append(f"missing input.{key}")
        elif expected_val is not None and got_input[key] != expected_val:
            issues.append(f"input.{key}: expected={expected_val}  got={got_input[key]}")

    return len(issues) == 0, issues


# ── Display / batch ───────────────────────────────────────────────────────────
def print_result(
    tc: TestCase, raw: str, result: dict, ms: float, ok: bool, issues: list[str]
):
    print(f"\n{'✅' if ok else '❌'} [{tc.note}]")
    print(f"   Cmd    : {tc.cmd}")
    print(f"   Raw    : {raw}")
    print(f"   Parsed : {json.dumps(result)}")
    print(f"   Latency: {ms:.0f} ms")
    for issue in issues:
        print(f"   ⚠  {issue}")


def run_batch(base_url: str, tests: list[TestCase], label: str):
    print("=" * 70)
    print(f"  {label} — {len(tests)} cases")
    print(f"  Server : {base_url}")
    print("=" * 70)

    passed, total_ms, failures = 0, 0.0, []

    for tc in tests:
        raw, result, ms = call_server(base_url, tc.cmd)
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
    print(f"  Avg lat : {total_ms / len(tests):.0f} ms  (includes HTTP round-trip)")
    if failures:
        print(f"\n  FAILURES ({len(failures)}):")
        for tc, issues in failures:
            print(f"    • [{tc.note}]  {tc.cmd}")
            for i in issues:
                print(f"        ↳ {i}")
    print("=" * 70)


# ── Health check ──────────────────────────────────────────────────────────────
def check_health(base_url: str):
    try:
        resp = requests.get(f"{base_url}/v1/models", timeout=5)
        resp.raise_for_status()
        models = [m["id"] for m in resp.json().get("data", [])]
        print(f"[serve] Server online — models: {models}\n")
    except Exception as e:
        print(f"[ERROR] Server not reachable at {base_url}: {e}")
        print("        Start it with:  python serve.py")
        raise SystemExit(1)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL, help="Base URL of serve.py")
    ap.add_argument("--cmd", default=None, help="Run a single command")
    ap.add_argument("--interactive", action="store_true", help="Interactive REPL")
    ap.add_argument("--quick", action="store_true", help="Run 10-case quick suite")
    args = ap.parse_args()

    check_health(args.url)

    if args.cmd:
        raw, result, ms = call_server(args.url, args.cmd)
        print(f"Command : {args.cmd}")
        print(f"Raw     : {raw}")
        print(f"Parsed  : {json.dumps(result, indent=2)}")
        print(f"Latency : {ms:.0f} ms")
        return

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
            raw, result, ms = call_server(args.url, cmd)
            print(f"Raw    : {raw}")
            print(f"Parsed : {json.dumps(result, indent=2)}")
            print(f"Latency: {ms:.0f} ms\n")
        return

    tests = QUICK_TESTS if args.quick else TESTS
    label = "QUICK TEST (via HTTP)" if args.quick else "FULL TEST SUITE (via HTTP)"
    run_batch(args.url, tests, label)


if __name__ == "__main__":
    main()
