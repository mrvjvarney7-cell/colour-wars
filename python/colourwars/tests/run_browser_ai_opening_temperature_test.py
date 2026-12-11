"""Covers A5, the opening temperature for the browser AI: for the first
AI_OPENING_TEMPERATURE_PLIES plies of a LIVE game an AI seat samples its
move in proportion to MCTS visit counts rather than always taking the
most-visited one. Without it, MCTS play is fully deterministic, so two
identical bots replay a bit-identical game every time.

Three scenarios share browser_ai_opening_temperature_test.html:

- "unit" pins MCTS.sampleActionByVisits's own arithmetic, including the
  exact cumulative-interval boundaries, that it draws once per call, that
  greedy selection is argmax of the same visit counts it samples from, and
  its two degenerate cases (no child visited -> greedy, no legal move ->
  null).

- "rng-low"/"rng-high" drive the real page with Math.random pinned to
  opposite ends of its range and report the AI's actual first move. This
  file then asserts those two moves DIFFER, which is the whole point and the
  thing a unit test cannot show: MCTS.runMcts is deterministic, and so is
  bestAction, so the same position can only produce two different AI moves
  if live play is really sampling. If A5 were reverted, both loads would
  return the identical greedy move and this test would fail.

Run with: python -m colourwars.tests.run_browser_ai_opening_temperature_test
"""

from __future__ import annotations

import json
import os
import re
import subprocess

from colourwars.tests.run_browser_e2e import find_edge

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
TEST_PAGE = os.path.join(REPO_ROOT, "browser_ai_opening_temperature_test.html")

SCENARIOS = [
    ("unit", ""),
    ("rng-low", "?rng=low"),
    ("rng-high", "?rng=high"),
]


def main():
    edge = find_edge()
    base_url = "file:///" + os.path.abspath(TEST_PAGE).replace("\\", "/")

    results = {}
    overall_ok = True
    for name, suffix in SCENARIOS:
        result = subprocess.run(
            [edge, "--headless=new", "--disable-gpu", "--no-sandbox", "--allow-file-access-from-files",
             "--virtual-time-budget=40000", "--dump-dom", base_url + suffix],
            capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace",
        )
        match = re.search(r"<title>RESULT:(.*?)</title>", result.stdout, re.DOTALL)
        if not match:
            results[name] = {"ok": False, "reason": "no RESULT in dumped DOM"}
            overall_ok = False
            continue
        data = json.loads(match.group(1))
        results[name] = data
        if not data.get("ok", False):
            overall_ok = False

    # The cross-load assertion - see this module's docstring. Deliberately
    # made here rather than inside the fixture: no single page load can
    # observe both halves, because each one pins Math.random differently
    # before the game it drives.
    low = results.get("rng-low", {})
    high = results.get("rng-high", {})
    sampling_check = {"lowAiMove": low.get("aiMove"), "highAiMove": high.get("aiMove")}
    if not (low.get("ok") and high.get("ok")):
        sampling_check["ok"] = False
        sampling_check["reason"] = "a live-play scenario failed, so its AI move proves nothing"
    elif low.get("aiMove") is None or high.get("aiMove") is None:
        sampling_check["ok"] = False
        sampling_check["reason"] = "a live-play scenario reported no AI move"
    elif low["aiMove"] == high["aiMove"]:
        sampling_check["ok"] = False
        sampling_check["reason"] = (
            f"both rng extremes played {low['aiMove']} - live play is still deterministic, "
            "so the opening temperature is not in effect"
        )
    else:
        sampling_check["ok"] = True
    if not sampling_check["ok"]:
        overall_ok = False
    results["samplingCheck"] = sampling_check

    print(json.dumps(results, indent=2))
    print(f"\n{'PASS' if overall_ok else 'FAIL'}: AI opening-temperature test "
          f"(unit={results.get('unit', {}).get('ok')}, "
          f"sampling={sampling_check.get('ok')}, "
          f"moves={sampling_check['lowAiMove']} vs {sampling_check['highAiMove']}).")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
