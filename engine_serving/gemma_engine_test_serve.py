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
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_URL = "http://localhost:8010"
MODEL_NAME = "gridiron-rams-gemma"


# ── Test cases (same as test_gemma_trt.py) ────────────────────────────────────
@dataclass
class TestCase:
    cmd: str
    expected_action: str
    expected_data: dict = field(default_factory=dict)
    note: str = ""


TESTS = [
    TestCase("turn on the living room lights", "light.turn_on", {}, "simple on"),
    TestCase("turn off the kitchen lights", "light.turn_off", {}, "simple off"),
    TestCase("toggle the hallway light", "light.toggle", {}, "toggle"),
    TestCase("switch on the coffee machine", "switch.on", {}, "switch on"),
    TestCase("switch off the fan", "switch.off", {}, "switch off"),
    TestCase(
        "set the bedroom lights to 50%",
        "light.turn_on",
        {"brightness_pct": 50},
        "brightness 50%",
    ),
    TestCase(
        "dim the living room to 20 percent",
        "light.turn_on",
        {"brightness_pct": 20},
        "brightness 20%",
    ),
    TestCase(
        "set the kitchen lights to full brightness",
        "light.turn_on",
        {},
        "brightness 100%",
    ),
    TestCase("make the office light brighter", "light.turn_on", {}, "brightness vague"),
    TestCase("make the living room lights red", "light.turn_on", {}, "color red"),
    TestCase("change the bedroom light to blue", "light.turn_on", {}, "color blue"),
    TestCase(
        "set the kitchen light to warm white", "light.turn_on", {}, "color warm white"
    ),
    TestCase(
        "set the office light to 4000 kelvin",
        "light.turn_on",
        {"color_temp_kelvin": 4000},
        "color temp kelvin",
    ),
    TestCase(
        "enable colorloop on the dining room light",
        "light.turn_on",
        {"effect": "colorloop"},
        "effect colorloop",
    ),
    TestCase(
        "enable pulse mode on the living room light",
        "light.turn_on",
        {},
        "effect pulse",
    ),
    TestCase(
        "enable rainbow mode on the bedroom light",
        "light.turn_on",
        {},
        "effect rainbow",
    ),
    TestCase(
        "turn on the attic light over 5 seconds",
        "light.turn_on",
        {"transition": 5},
        "transition 5s",
    ),
    TestCase(
        "turn off the hallway light slowly", "light.turn_off", {}, "transition vague"
    ),
    TestCase(
        "turn on the living room and kitchen lights",
        "light.turn_on",
        {},
        "multi-entity",
    ),
    TestCase("play some music in the kitchen", "error", {}, "unsupported: music"),
    TestCase(
        "set the thermostat to 72 degrees", "error", {}, "unsupported: thermostat"
    ),
    TestCase("activate the security system", "error", {}, "unsupported: security"),
    TestCase("turn on the TV", "error", {}, "unsupported: TV"),
    TestCase("set the air purifier to max", "error", {}, "unsupported: purifier"),
]

QUICK_TESTS = [
    TestCase("turn on the living room lights", "light.turn_on", {}, "simple on"),
    TestCase("turn off the kitchen lights", "light.turn_off", {}, "simple off"),
    TestCase("toggle the hallway light", "light.toggle", {}, "toggle"),
    TestCase(
        "set the bedroom lights to 50%",
        "light.turn_on",
        {"brightness_pct": 50},
        "brightness",
    ),
    TestCase("make the living room lights red", "light.turn_on", {}, "color"),
    TestCase(
        "enable colorloop on the dining room light",
        "light.turn_on",
        {"effect": "colorloop"},
        "effect",
    ),
    TestCase("switch on the coffee machine", "switch.on", {}, "switch on"),
    TestCase("switch off the fan", "switch.off", {}, "switch off"),
    TestCase("play some music", "error", {}, "unsupported"),
    TestCase("set the thermostat to 72 degrees", "error", {}, "unsupported"),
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
