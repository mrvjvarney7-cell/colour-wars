"""Rust paired eval with per-side simulation counts (opponent_num_simulations).

Kept at the Python level as well as in paired_eval.rs's own tests because
this machine's Application Control policy can block freshly built cargo test
binaries while still loading the extension module.
"""
import numpy as np
import pytest

rs = pytest.importorskip("colourwars_rs")

from colourwars.env import ColourWarsEnv

ACTIONS = 49
OPENINGS = [[24, 17], [10, 30, 5]]


def _ascending(states):
    k = states.shape[0]
    return np.tile(np.arange(ACTIONS, dtype=np.float32), (k, 1)), np.zeros((k, 4), np.float32)


def _flat(states):
    k = states.shape[0]
    return np.zeros((k, ACTIONS), np.float32), np.zeros((k, 4), np.float32)


def _key(records):
    return sorted((r.opening_index, r.candidate_seat, tuple(r.search_moves), r.move_count) for r in records)


def test_zero_simulations_plays_the_raw_policy_argmax():
    records = rs.run_batched_paired_eval_rust(_ascending, _ascending, OPENINGS, num_simulations=0,
                                              batch_size=8, max_moves=30, opponent_num_simulations=0)
    assert len(records) == 2 * len(OPENINGS)
    checked = 0
    for rec in records:
        env = ColourWarsEnv(2)
        for a in OPENINGS[rec.opening_index]:
            env = env.step(a)
        for a in rec.search_moves:
            assert a == max(env.legal_moves())
            env = env.step(a)
            checked += 1
    assert checked > 0


def test_equal_counts_match_the_symmetric_call():
    a = rs.run_batched_paired_eval_rust(_flat, _flat, OPENINGS, num_simulations=4, batch_size=8, max_moves=40)
    b = rs.run_batched_paired_eval_rust(_flat, _flat, OPENINGS, num_simulations=4, batch_size=8, max_moves=40,
                                        opponent_num_simulations=4)
    assert _key(a) == _key(b)


def test_asymmetric_counts_complete_every_game():
    records = rs.run_batched_paired_eval_rust(_flat, _flat, OPENINGS, num_simulations=0, batch_size=8,
                                              max_moves=40, opponent_num_simulations=16)
    assert sorted((r.opening_index, r.candidate_seat) for r in records) == [(0, 0), (0, 1), (1, 0), (1, 1)]
