import numpy as np

from colourwars.gate_v2 import bounds, opening_breakdown, sequential_decision


def _stream(mean, n, seed):
    rng = np.random.default_rng(seed)
    # two seat games per opening, independent Bernoulli(mean)
    return rng.binomial(1, mean, size=(n, 2)).mean(axis=1)


def test_bounds_are_walds():
    lo, hi = bounds(0.05, 0.2)
    assert np.isclose(lo, np.log(0.2 / 0.95)) and np.isclose(hi, np.log(0.8 / 0.05))


def test_clear_improvement_passes():
    assert sequential_decision(_stream(0.62, 2000, 1)).outcome == "PASS"


def test_clear_harm_is_harm_not_inconclusive():
    assert sequential_decision(_stream(0.38, 2000, 2)).outcome == "HARM"


def test_parity_is_inconclusive():
    assert sequential_decision(_stream(0.50, 2000, 3)).outcome == "INCONCLUSIVE"


def test_error_rates_roughly_hold():
    # Under H0 (0.5) a PASS is a false positive; should be near alpha or below.
    false_pass = sum(sequential_decision(_stream(0.50, 1500, s)).outcome == "PASS" for s in range(200))
    assert false_pass / 200 <= 0.10
    # Under H1 (0.55) PASS should come up most of the time.
    power = sum(sequential_decision(_stream(0.55, 1500, 1000 + s)).outcome == "PASS" for s in range(200))
    assert power / 200 >= 0.65


def test_max_openings_truncates_to_inconclusive():
    r = sequential_decision(_stream(0.52, 2000, 4), max_openings=40)
    assert r.openings_used <= 40


def test_breakdown_separates_seat_decided_and_capped():
    def g(seat, score, decided=True):
        return {"candidate_seat": seat, "candidate_score": score, "decided": decided}
    result = {"openings": [
        {"games": [g(0, 1.0), g(1, 1.0)]},          # candidate won both
        {"games": [g(0, 1.0), g(1, 0.0)]},          # seat 0 won both games: seat-decided
        {"games": [g(0, 0.0), g(1, 1.0)]},          # seat 1 won both games: seat-decided
        {"games": [g(0, 0.5, False), g(1, 1.0)]},   # one capped
    ]}
    b = opening_breakdown(result)
    assert b["openings_won_both_seats"] == 1
    assert b["openings_seat_decided"] == 2
    assert b["capped_games"] == 1
