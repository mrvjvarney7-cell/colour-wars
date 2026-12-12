"""Proposed paired-bootstrap-v2 decision rule: a three-outcome sequential test.

NOT wired into promotion. `paired-bootstrap-v1` (evaluate.py) remains the
gate of record; this is the reference implementation for GATE_V2_PROPOSAL.md
so the proposal can be checked against real results before anyone adopts it.

The unit is an OPENING: the mean of its two seat-swapped games, so first-seat
advantage cancels inside the unit (the same clustering evaluate.py uses).
Per-opening scores take values in {0, 0.25, 0.5, 0.75, 1}.

Two one-sided sequential probability ratio tests run on the same stream of
opening scores, using the normal approximation with a variance pooled from
the data seen so far (a GSPRT):

    pass  test:  H0 mu = 0.50   vs  H1 mu = 0.50 + effect
    harm  test:  H0 mu = 0.50   vs  H1 mu = 0.50 - effect

Outcome:
    PASS          the pass test accepts H1
    HARM          the harm test accepts H1
    INCONCLUSIVE  both accept H0, or max_openings is reached first

An arm that is merely "not better" is INCONCLUSIVE, not a failure. That is
the point: v1 reports a single CI, so "no evidence of improvement" and
"evidence of harm" both read as do_not_promote.

Capped games and seat-decided openings (both seats won by the same seat
position, i.e. the opening decides the result rather than the players) are
reported separately and never dropped: dropping them would filter on the
outcome.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DEFAULT_EFFECT = 0.05
DEFAULT_ALPHA = 0.05
DEFAULT_BETA = 0.20
MIN_OPENINGS_BEFORE_DECISION = 30   # the pooled variance is unusable before this
VARIANCE_FLOOR = 0.01               # guards the first, possibly all-equal, openings


@dataclass
class SprtResult:
    outcome: str                    # PASS / HARM / INCONCLUSIVE
    openings_used: int
    mean_score: float
    llr_pass: float
    llr_harm: float
    bounds: tuple[float, float]
    stopped_early: bool
    trace: list = field(default_factory=list)


def bounds(alpha: float = DEFAULT_ALPHA, beta: float = DEFAULT_BETA) -> tuple[float, float]:
    """Wald's boundaries: accept H0 at or below the first, H1 at or above the second."""
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def _llr(scores: np.ndarray, mu0: float, mu1: float) -> float:
    var = max(float(np.var(scores, ddof=1)) if len(scores) > 1 else 0.0, VARIANCE_FLOOR)
    n = len(scores)
    s = float(scores.sum())
    # sum of log N(x; mu1, var) - log N(x; mu0, var)
    return ((mu1 - mu0) * s - n * (mu1 ** 2 - mu0 ** 2) / 2) / var


def sequential_decision(opening_scores, effect: float = DEFAULT_EFFECT, alpha: float = DEFAULT_ALPHA,
                        beta: float = DEFAULT_BETA, max_openings: int | None = None) -> SprtResult:
    """Consume per-opening scores in order; stop at the first decision."""
    x = np.asarray(list(opening_scores), dtype=np.float64)
    if max_openings is not None:
        x = x[:max_openings]
    lo, hi = bounds(alpha, beta)
    pass_state = harm_state = None
    trace = []
    llr_p = llr_h = 0.0
    for n in range(1, len(x) + 1):
        if n < MIN_OPENINGS_BEFORE_DECISION:
            continue
        seen = x[:n]
        llr_p = _llr(seen, 0.5, 0.5 + effect)
        llr_h = _llr(seen, 0.5, 0.5 - effect)
        trace.append((n, llr_p, llr_h))
        if pass_state is None:
            pass_state = "H1" if llr_p >= hi else "H0" if llr_p <= lo else None
        if harm_state is None:
            harm_state = "H1" if llr_h >= hi else "H0" if llr_h <= lo else None
        if pass_state == "H1":
            return SprtResult("PASS", n, float(seen.mean()), llr_p, llr_h, (lo, hi), n < len(x), trace)
        if harm_state == "H1":
            return SprtResult("HARM", n, float(seen.mean()), llr_p, llr_h, (lo, hi), n < len(x), trace)
        if pass_state == "H0" and harm_state == "H0":
            return SprtResult("INCONCLUSIVE", n, float(seen.mean()), llr_p, llr_h, (lo, hi), n < len(x), trace)
    return SprtResult("INCONCLUSIVE", len(x), float(x.mean()) if len(x) else float("nan"),
                      llr_p, llr_h, (lo, hi), False, trace)


def opening_breakdown(result: dict) -> dict:
    """Separate counts the v1 report folds together. Expects evaluate.py's
    result dict (openings[*].games[*] with candidate_seat, candidate_score,
    decided)."""
    capped = seat_decided = both_candidate = both_opponent = split = 0
    for opening in result["openings"]:
        games = opening["games"]
        capped += sum(1 for g in games if not g["decided"])
        if len(games) != 2 or not all(g["decided"] for g in games):
            continue
        s = [g["candidate_score"] for g in games]
        if s == [1.0, 1.0]:
            both_candidate += 1
        elif s == [0.0, 0.0]:
            both_opponent += 1
        else:
            split += 1
            # Candidate won one seat and lost the other. If the winner both
            # times sat in the same seat, the opening decided the result.
            winner_seats = [g["candidate_seat"] if g["candidate_score"] == 1.0 else 1 - g["candidate_seat"]
                            for g in games]
            if winner_seats[0] == winner_seats[1]:
                seat_decided += 1
    n = len(result["openings"])
    return {"openings": n, "capped_games": capped,
            "openings_won_both_seats": both_candidate, "openings_lost_both_seats": both_opponent,
            "openings_split": split, "openings_seat_decided": seat_decided,
            "seat_decided_rate": seat_decided / n if n else 0.0}
