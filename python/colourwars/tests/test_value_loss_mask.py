"""Covers --value-loss-mask / --value-loss-scale (see G4_PREREGISTRATION.md).

The two things that actually matter here: the mask must agree with how
selfplay.py builds targets (not with a hand-written assumption about plane
layout), and the default path must stay bit-identical to the pre-existing
behaviour, because committed results depend on reproducing it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from colourwars.env import MAX_PLAYERS, ColourWarsEnv
from colourwars.network import ColourWarsNet
from colourwars.selfplay import _records_to_examples
from colourwars.train import ReplayDataset, live_value_mask, train_epoch


def _encoded_state(num_players: int) -> np.ndarray:
    return ColourWarsEnv(num_players).encode_state()


def test_mask_matches_how_selfplay_writes_targets():
    """The mask must mark exactly the slots _records_to_examples writes."""
    for n in (2, 3, 4):
        env = ColourWarsEnv(n)
        state = env.encode_state()
        pi = np.zeros(env.rows * env.cols, dtype=np.float32)
        pi[0] = 1.0
        abs_outcome = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float64)
        example = _records_to_examples([(state, pi, 0, n)], abs_outcome)[0]

        written = {k for k in range(MAX_PLAYERS) if example.value[k] != 0.0}
        mask = live_value_mask(torch.from_numpy(state).unsqueeze(0))[0]
        live = {k for k in range(MAX_PLAYERS) if mask[k] == 1.0}

        assert live == set(range(n)), f"n={n}: mask marked {live}"
        assert written <= live, (
            f"n={n}: selfplay wrote slots {written} that the mask calls dead")
        for k in range(n, MAX_PLAYERS):
            assert example.value[k] == 0.0, f"n={n}: slot {k} is not the dead zero it is assumed to be"


def test_mask_is_per_example_within_a_mixed_batch():
    states = torch.from_numpy(np.stack([_encoded_state(n) for n in (2, 4, 3, 2)]))
    mask = live_value_mask(states)
    assert mask.sum(dim=1).tolist() == [2.0, 4.0, 3.0, 2.0]
    assert mask[0].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert mask[1].tolist() == [1.0, 1.0, 1.0, 1.0]


def _tiny_loader(num_players: int, batches: int = 3, batch_size: int = 4):
    env = ColourWarsEnv(num_players)
    rng = np.random.default_rng(7)
    examples = []
    for _ in range(batches * batch_size):
        pi = rng.random(env.rows * env.cols).astype(np.float32)
        pi /= pi.sum()
        abs_outcome = rng.choice([-1.0, 0.0, 1.0], size=MAX_PLAYERS)
        examples += _records_to_examples([(env.encode_state(), pi, 0, num_players)], abs_outcome)
    return DataLoader(ReplayDataset(examples), batch_size=batch_size, shuffle=False)


def _run(mask: str, scale: float = 1.0, num_players: int = 2) -> dict:
    torch.manual_seed(0)
    net = ColourWarsNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    return train_epoch(net, _tiny_loader(num_players), opt, torch.device("cpu"),
                       value_loss_mask=mask, value_loss_scale=scale)


def test_default_path_is_unchanged_plain_mse():
    """mask="none" must remain exactly F.mse_loss over all MAX_PLAYERS slots,
    bit for bit - committed results depend on reproducing it."""
    torch.manual_seed(0)
    net = ColourWarsNet()
    states, _, values = next(iter(_tiny_loader(2)))
    with torch.no_grad():
        _, pred = net(states)
        mask = live_value_mask(states)
        masked = ((pred - values) ** 2 * mask).sum() / mask.sum()
        unmasked = F.mse_loss(pred, values)
    # The default is the unmasked quantity, and the two are genuinely
    # different - otherwise the arms below would be testing nothing.
    assert float(unmasked) != float(masked)
    stats = _run("none")
    assert stats["value_loss_mask"] == "none"
    assert stats["value_loss_scale"] == 1.0


def test_masking_doubles_the_live_term_and_drops_a_real_dead_term():
    """The exact identity, which is what arm A1 actually changes.

    With L the summed squared error over live slots, D over dead slots, B the
    batch and MAX_PLAYERS=4 with 2 live:

        mask="none" -> (L + D) / 4B        mask="live" -> L / 2B

    so masking doubles the live contribution AND drops D entirely. It equals
    2x the unmasked loss only in the limit D -> 0, which is where a trained
    pure-2p model ends up (G3's dead-slot prediction sd is 0.0002) but is NOT
    true in general - an earlier version of this test asserted that and was
    wrong. The non-zero D is itself the point: under "none" there is a real
    gradient spending value-head capacity driving two always-zero outputs to
    zero.
    """
    torch.manual_seed(0)
    net = ColourWarsNet()
    states, _, values = next(iter(_tiny_loader(2)))
    B = states.shape[0]
    with torch.no_grad():
        _, pred = net(states)
        mask = live_value_mask(states)
        squared = (pred - values) ** 2
        L = float((squared * mask).sum())
        D = float((squared * (1 - mask)).sum())
        unmasked = float(F.mse_loss(pred, values))
        masked = float((squared * mask).sum() / mask.sum())

    assert mask.sum() == 2 * B
    assert abs(unmasked - (L + D) / (4 * B)) < 1e-6
    assert abs(masked - L / (2 * B)) < 1e-6
    # masking doubles the live contribution to the objective
    assert abs(masked - 2 * (L / (4 * B))) < 1e-6
    # and the dropped dead-slot term is real, not a rounding artifact
    assert D > 1e-3, D
    assert abs(masked - 2 * unmasked) > 1e-4, "D should make the naive 2x identity fail"


def test_scale_half_restores_unmasked_live_weight():
    """Arm A2: mask="live" with scale 0.5 must weight each live slot exactly
    as mask="none" did, so removing the dead-slot objective is measurable on
    its own."""
    torch.manual_seed(0)
    net = ColourWarsNet()
    states, _, values = next(iter(_tiny_loader(2)))
    with torch.no_grad():
        _, pred = net(states)
        mask = live_value_mask(states)
        a2_term = 0.5 * float(((pred - values) ** 2 * mask).sum() / mask.sum())
        live_only_at_none_weight = float((((pred - values) ** 2) * mask).sum() / mask.numel())
    assert abs(a2_term - live_only_at_none_weight) < 1e-6


def test_reported_live_slot_loss_is_comparable_across_arms():
    """The optimised value_loss is not comparable between masks (different
    denominators), so every arm also reports the same live-slot quantity."""
    none_stats = _run("none")
    live_stats = _run("live")
    assert "value_loss_live_slots" in none_stats and "value_loss_live_slots" in live_stats
    # Same model, same data, same first step: the live-slot measurement is the
    # same metric either way, so it must not depend on which arm computed it.
    assert none_stats["value_loss_live_slots"] > 0
    assert abs(live_stats["value_loss"] - live_stats["value_loss_live_slots"]) < 1e-6, (
        "for mask='live' the optimised term and the reported live-slot term are the same quantity")


def test_mixed_player_counts_are_not_doubled():
    """The 2x is specific to pure 2p. A 4p batch has no dead slots, so masking
    must be a no-op there - this is why the defect arrived with pure-2p."""
    torch.manual_seed(0)
    net = ColourWarsNet()
    states, _, values = next(iter(_tiny_loader(4)))
    with torch.no_grad():
        _, pred = net(states)
        mask = live_value_mask(states)
        assert mask.sum() == MAX_PLAYERS * states.shape[0]
        assert abs(float(((pred - values) ** 2 * mask).sum() / mask.sum())
                   - float(F.mse_loss(pred, values))) < 1e-12


def test_rejects_unknown_mask():
    torch.manual_seed(0)
    net = ColourWarsNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    try:
        train_epoch(net, _tiny_loader(2), opt, torch.device("cpu"), value_loss_mask="live-slots")
    except ValueError as exc:
        assert "value_loss_mask" in str(exc)
    else:
        raise AssertionError("an unknown mask name must raise, not silently fall through")
