"""Covers hash routing, added on top of showScreen(): nav-equivalent actions
(open/close History and Rules) keep location.hash in sync, a bare hash write
(simulating the browser's own back/forward, since headless Edge with
--virtual-time-budget can't drive real navigation) moves the screen the
other way, an unrecognized route leaves the current screen alone, a
bookmarked hash-only link lands directly on that screen, and - the one that
actually matters - a ?cwn= link always wins over any hash also present in
the URL.

Also covers two things added later:

- A4's `&mode=analysis`, including that an unrecognized mode value still
  opens the plain live game a bare ?cwn= link has always opened.
- The mid-game hashchange guard (A3), whose only verification until now was
  a throwaway scratch script - declining the confirm has to keep the board
  AND push location.hash back without re-prompting, and accepting has to
  still navigate.

browser_routing_test.html is one fixture shared by every load below (see
SCENARIOS), each hitting a different URL shape; its driver script picks
which scenario to run from location.search/location.hash at load time. All
of them must pass for this to report success.

Run with: python -m colourwars.tests.run_browser_routing_test
"""

from __future__ import annotations

import json
import os
import re
import subprocess

from colourwars.tests.run_browser_e2e import find_edge

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
TEST_PAGE = os.path.join(REPO_ROOT, "browser_routing_test.html")

# A minimal, hand-built 2p position - only used by the cwn scenarios, which
# don't care what's on the board, only that the game screen ends up showing.
TEST_CWN = "dc5/7/7/7/7/7/7 0 - 2"

SCENARIOS = [
    ("mid-session", ""),
    ("hash-only", "#/rules"),
    ("hash-bots", "#/bots"),
    ("hash-about", "#/about"),
    ("hash-legacy-engine", "#/engine"),
    ("cwn-no-hash", "?cwn=" + TEST_CWN),
    ("cwn-with-hash", "?cwn=" + TEST_CWN + "#/games"),
    # A4. The unknown-mode scenario is the one protecting the existing
    # format: every ?cwn= link already in someone's messages or bookmarks
    # has to keep opening a live, continuable game, so anything that is not
    # exactly mode=analysis must fall through to that - including a value
    # this build has never heard of.
    ("cwn-mode-analysis", "?cwn=" + TEST_CWN + "&mode=analysis"),
    ("cwn-mode-unknown", "?cwn=" + TEST_CWN + "&mode=totally-unknown"),
    ("cwn-mode-analysis-with-hash", "?cwn=" + TEST_CWN + "&mode=analysis#/games"),
    ("midgame-guard", "?scenario=midgame-guard"),
]


def main():
    edge = find_edge()
    base_url = "file:///" + os.path.abspath(TEST_PAGE).replace("\\", "/")

    results = {}
    overall_ok = True
    for name, suffix in SCENARIOS:
        result = subprocess.run(
            [edge, "--headless=new", "--disable-gpu", "--no-sandbox", "--allow-file-access-from-files",
             "--virtual-time-budget=10000", "--dump-dom", base_url + suffix],
            capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace",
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

    print(json.dumps(results, indent=2))
    print(f"\n{'PASS' if overall_ok else 'FAIL'}: routing test ({sum(1 for r in results.values() if r.get('ok'))}/{len(SCENARIOS)} scenarios ok).")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
