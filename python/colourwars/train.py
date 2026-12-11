"""Restart-safe training loop with immutable learner/champion identities.

Usage:
    python -m colourwars.train --iterations 3 --games-per-iter 20 \
        --simulations 100 --epochs 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import uuid
from pathlib import Path

from colourwars.gseries import apply_authoritative_config, generation_label, load_branch_config

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from colourwars.board_symmetry import transform_policy, transform_state, valid_symmetries
from colourwars.evaluate import EvalDistinctnessError, evaluate_vs_random, evaluate_vs_checkpoint_2p_paired
from colourwars.evaluate import DEFAULT_MAX_CAP_RATE, _generate_distinct_random_openings
from colourwars.experiment import (
    ExperimentStore, TRAINING_REGIME_VERSION, atomic_json_write, atomic_torch_write,
    capture_rng_state, load_into_training, load_legacy_weights, make_checkpoint_bundle,
    restore_rng_state,
)
from colourwars.env import MAX_PLAYERS
from colourwars.network import ColourWarsNet
from colourwars.selfplay import TrainingExample, generate_selfplay_games, generate_selfplay_games_batched, play_one_game
from colourwars.regime import (
    EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS,
    HARD_MOVE_CAP_DEFAULT, TRAINING_REGIME_VERSION as CAP1200_TRAINING_REGIME,
    validate_official_caps, validate_resume_cap_request,
)

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
TRAINING_LOG_PATH = os.path.join(CHECKPOINT_DIR, "training_log.jsonl")

# If win rate vs previous-best stays in this "no clear improvement" band for
# this many consecutive iterations, flag it - see check_stagnation().
STAGNATION_BAND = (0.40, 0.60)
STAGNATION_WINDOW = 5

# Elo is tracked purely as a reporting/diagnostic metric (see win_rate_to_elo_diff
# below) - it does NOT drive promotion, which still uses the win-rate-vs-best
# threshold below. It's only ever meaningful relative to this run's own
# checkpoint lineage, not an absolute/external scale: the first best.pt this
# run's log has Elo history for is anchored at INITIAL_ELO, and every later
# rating is a relative estimate of strength gained or lost from there.
INITIAL_ELO = 1000.0


def lr_for_iteration(base_lr: float, iteration: int, decay_start_iteration: int,
                      decay_every: int, decay_gamma: float) -> float:
    """Learning rate for a given global iteration number under step decay:
    base_lr * decay_gamma ** ((iteration - decay_start_iteration) // decay_every),
    clamped to 0 steps before decay_start_iteration.

    Deliberately a pure function of the GLOBAL iteration number, not a
    stateful scheduler object (e.g. torch.optim.lr_scheduler.StepLR) stepped
    once per iteration - a stateful scheduler resets to base_lr every time
    the process restarts (optimizer state is never checkpointed - see
    save_checkpoint/load_checkpoint, which only persist the network), and
    this training run has already been restarted many times over its
    history. A schedule that silently un-decays on every restart is exactly
    the "stale process runs different code/values than what's on disk"
    failure class this codebase has hit repeatedly (see AGREED_NOT_IMPLEMENTED.md);
    computing purely from `iteration` makes the rate identical regardless of
    how many times the process has been relaunched.

    decay_gamma defaults to 1.0 (see --lr-decay-gamma) - a no-op multiplier,
    so decay is off unless explicitly enabled, matching --eval-simulations'
    already-learned lesson: don't let a numeric default silently start
    doing something different than before."""
    steps = max(0, iteration - decay_start_iteration) // decay_every
    return base_lr * (decay_gamma ** steps)


def win_rate_to_elo_diff(win_rate: float) -> float:
    """Maximum-likelihood Elo difference implied by a win rate against a
    fixed-strength opponent, under the standard logistic Elo model:
    win_rate = 1 / (1 + 10**(-diff/400)), solved for diff. Clamped away from
    0/1 (which imply an infinite gap) since a real match result - even a
    100/100 sweep - never actually proves infinite skill difference."""
    s = min(max(win_rate, 0.02), 0.98)
    return 400.0 * math.log10(s / (1.0 - s))


def write_eval_breakdown(iteration: int, gating_result: dict) -> str:
    """Persists the full per-opening gating breakdown (wins/draws/losses,
    every opening's own candidate_seat/decided/candidate_score/move_count/
    reason - see evaluate_vs_checkpoint_2p_paired's docstring) so a gate
    result can be audited after the fact instead of trusting a single
    win-rate number. Pulled out as its own function specifically so it's a
    unit the test suite can call and assert against directly
    (test_eval_breakdown_persistence.py) - this exact write silently
    stopped happening once before (a live process ran code from before this
    line existed) with nothing catching it until it was needed weeks later."""
    breakdown_path = os.path.join(CHECKPOINT_DIR, f"eval_breakdown_iter{iteration}.json")
    with open(breakdown_path, "w") as f:
        json.dump(gating_result, f)
    return breakdown_path


def append_log(record: dict):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(TRAINING_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def append_log_once(record: dict):
    """Idempotent event append for crash recovery after a completed decision."""
    event_id = record.get("evaluation_id")
    if event_id and any(r.get("evaluation_id") == event_id for r in read_log()):
        return
    append_log(record)


def read_log() -> list:
    if not os.path.exists(TRAINING_LOG_PATH):
        return []
    records = []
    with open(TRAINING_LOG_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def check_stagnation(history: list) -> str | None:
    """Returns a human-readable warning string if the recent history shows no
    clear improvement (win rate vs previous-best stuck near 50%) or the
    losses look like they've plateaued/diverged, else None."""
    # Non-eval marker records (an elo_chain_reset rebaseline/boundary, or an
    # ungated iteration whose gate raised EvalDistinctnessError - see
    # write_eval_breakdown's caller in main()) have no
    # win_rate_vs_best/policy_loss/value_loss - exclude them so they can't
    # crash the window logic below or silently widen it.
    history = [r for r in history if "win_rate_vs_best" in r]

    if len(history) < STAGNATION_WINDOW:
        return None

    recent = history[-STAGNATION_WINDOW:]
    win_rates = [r["win_rate_vs_best"] for r in recent]
    lo, hi = STAGNATION_BAND
    if all(lo <= w <= hi for w in win_rates):
        return (
            f"STAGNATION WARNING: win rate vs previous-best has stayed within "
            f"[{lo:.0%}, {hi:.0%}] for the last {STAGNATION_WINDOW} iterations "
            f"({[f'{w:.0%}' for w in win_rates]}) - no clear sign of improvement."
        )

    for r in recent:
        pl, vl = r.get("policy_loss"), r.get("value_loss")
        if pl is not None and (math.isnan(pl) or math.isinf(pl)):
            return f"DIVERGENCE WARNING: policy_loss is {pl} at iteration {r['iteration']}."
        if vl is not None and (math.isnan(vl) or math.isinf(vl)):
            return f"DIVERGENCE WARNING: value_loss is {vl} at iteration {r['iteration']}."

    value_losses = [r["value_loss"] for r in recent]
    if value_losses[-1] > 2.0 * min(value_losses):
        return (
            f"DIVERGENCE WARNING: value_loss climbed from a recent low of "
            f"{min(value_losses):.4f} to {value_losses[-1]:.4f} within the last "
            f"{STAGNATION_WINDOW} iterations."
        )

    return None


class ReplayDataset(Dataset):
    def __init__(self, examples, symmetry_augment: bool = False):
        self.examples = examples
        # Off by default and must be explicitly opted into via
        # --symmetry-augment - matches the "pin explicitly, don't let it
        # come from a silent default" principle already applied to
        # --eval-simulations elsewhere in this file, after that exact
        # failure mode (a changed default silently taking effect on a
        # process nobody re-launched with the new value in mind) bit this
        # codebase once already.
        self.symmetry_augment = symmetry_augment

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex: TrainingExample = self.examples[idx]
        state, policy = ex.state, ex.policy
        if self.symmetry_augment:
            rows, cols = state.shape[-2], state.shape[-1]
            sym = random.choice(valid_symmetries(rows, cols))
            state = transform_state(state, sym)
            policy = transform_policy(policy, sym, rows, cols)
        return (
            torch.from_numpy(state),
            torch.from_numpy(policy),
            torch.from_numpy(ex.value),
        )


VALUE_LOSS_MASK_CHOICES = ("none", "live")


def live_value_mask(states: torch.Tensor) -> torch.Tensor:
    """Per-example 0/1 mask over the MAX_PLAYERS value slots, marking the ones
    a target actually carries.

    `selfplay.py`'s `_records_to_examples` allocates every value target as
    `np.zeros(MAX_PLAYERS)` and then writes only `range(n)`, so in an n-player
    game slots `n..MAX_PLAYERS-1` are identically zero - not "unknown", not
    "drawn", just absent. `n` is recoverable from the example itself:
    `env.encode_state` broadcasts a one-hot of num_players across planes
    `MAX_PLAYERS+2 ..`, which is also how `g3_official.py:nplayers()` reads it.
    Deriving the mask here rather than storing it means this works unchanged
    on every replay segment already on disk.
    """
    onehot = states[:, MAX_PLAYERS + 2:MAX_PLAYERS + 5, 0, 0]
    n = onehot.argmax(dim=1) + 2
    slots = torch.arange(MAX_PLAYERS, device=states.device).unsqueeze(0)
    return (slots < n.unsqueeze(1)).to(states.dtype)


def train_epoch(net: ColourWarsNet, loader: DataLoader, optimizer, device,
                value_loss_mask: str = "none", value_loss_scale: float = 1.0) -> dict:
    """One pass over `loader`.

    `value_loss_mask` selects what the value term is averaged over:

    - "none" (default, unchanged): `F.mse_loss` over all `MAX_PLAYERS` slots.
      In a pure-2p run that means half the value objective is "predict zero
      for two slots that are always zero", at equal weight to the only half
      carrying signal. Kept as the default because it is what every result in
      this project's history was produced under.
    - "live": averaged over the live slots only. For pure 2p this both removes
      the constant-zero objective and doubles the weight on real value signal.

    `value_loss_scale` multiplies the value term, so those two effects can be
    separated: mask="live" with scale=0.5 removes the dead-slot objective
    while leaving per-live-slot weight exactly where "none" had it. See
    G4_PREREGISTRATION.md, where that is arm A2.

    The default path is deliberately left calling `F.mse_loss` and adding the
    value term unscaled, so it stays numerically bit-identical to before this
    parameter existed - several committed results depend on reproducing it.
    """
    if value_loss_mask not in VALUE_LOSS_MASK_CHOICES:
        raise ValueError(f"value_loss_mask must be one of {VALUE_LOSS_MASK_CHOICES}, got {value_loss_mask!r}")
    net.train()
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_value_loss_live = 0.0
    n_batches = 0
    n_examples = 0

    for states, policies, values in loader:
        states = states.to(device)
        policies = policies.to(device)
        values = values.to(device)

        policy_logits, pred_values = net(states)
        log_probs = F.log_softmax(policy_logits, dim=1)
        policy_loss = -(policies * log_probs).sum(dim=1).mean()
        if value_loss_mask == "none":
            value_loss = F.mse_loss(pred_values, values)
        else:
            mask = live_value_mask(states)
            value_loss = ((pred_values - values) ** 2 * mask).sum() / mask.sum().clamp(min=1)
        value_term = value_loss if value_loss_scale == 1.0 else value_loss_scale * value_loss
        loss = policy_loss + value_term

        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Reported for every arm regardless of which objective was optimised,
        # because the optimised `value_loss` is not comparable across masks -
        # "none" divides by MAX_PLAYERS and "live" by the live-slot count.
        # Costs one extra masked mean per batch and affects no gradient.
        with torch.no_grad():
            live = live_value_mask(states)
            total_value_loss_live += float(
                (((pred_values.detach() - values) ** 2) * live).sum() / live.sum().clamp(min=1))

        total_policy_loss += policy_loss.item()
        total_value_loss += value_loss.item()
        n_batches += 1
        n_examples += states.shape[0]

    denom = max(n_batches, 1)
    return {
        "policy_loss": total_policy_loss / denom,
        "value_loss": total_value_loss / denom,
        "value_loss_live_slots": total_value_loss_live / denom,
        "total_loss": (total_policy_loss + total_value_loss) / denom,
        "value_loss_mask": value_loss_mask,
        "value_loss_scale": value_loss_scale,
        "batches": n_batches,
        "examples": n_examples,
    }


def summarize_selfplay_games(games_examples, max_moves: int) -> dict:
    """Compact persisted accounting derived without changing game execution."""
    games = []
    for index, game in enumerate(games_examples):
        examples = game["examples"] if isinstance(game, dict) else game
        length = len(examples)
        first = examples[0]
        n_players = int(np.argmax(first.state[MAX_PLAYERS + 2:MAX_PLAYERS + 5, 0, 0])) + 2
        terminal = any(bool(np.any(ex.value[:n_players] == 1.0)) for ex in examples[-1:])
        games.append({"game_index": index, "num_players": n_players, "plies": length,
                      "terminal": terminal, "capped": length == max_moves and not terminal})
    lengths = np.asarray([g["plies"] for g in games], dtype=np.int64)
    by_players = {}
    for n in (2, 3, 4):
        selected_games = [g for g in games if g["num_players"] == n]
        selected_lengths = [g["plies"] for g in selected_games]
        by_players[str(n)] = {"games": len(selected_games), "terminal": sum(g["terminal"] for g in selected_games),
                             "capped": sum(g["capped"] for g in selected_games),
                             "mean_plies": float(np.mean(selected_lengths)) if selected_lengths else None,
                             "median_plies": float(np.median(selected_lengths)) if selected_lengths else None,
                             "examples": int(sum(selected_lengths))}
    return {"games": games, "game_count": len(games), "total_examples": int(lengths.sum()),
            "total_plies": int(lengths.sum()), "mean_plies": float(lengths.mean()),
            "median_plies": float(np.median(lengths)),
            "p75_plies": float(np.percentile(lengths, 75)), "p90_plies": float(np.percentile(lengths, 90)),
            "p95_plies": float(np.percentile(lengths, 95)), "max_plies": int(lengths.max()),
            "over_300": int((lengths > 300).sum()), "over_600": int((lengths > 600).sum()),
            "over_900": int((lengths > 900).sum()), "capped": sum(g["capped"] for g in games),
            "by_player_count": by_players}


def generate_selfplay(net: ColourWarsNet, device, args, num_games: int, seed: int):
    """Shared self-play call used both for a normal iteration and for the
    optional buffer prefill below - same backend selection either way."""
    if args.selfplay_backend == "rust":
        from colourwars.rust_selfplay import generate_selfplay_games_rust
        return generate_selfplay_games_rust(
            net, device, num_games,
            num_simulations=args.simulations, batch_size=args.selfplay_batch_size,
            max_moves=args.selfplay_max_moves, seed=seed,
        )
    elif args.selfplay_batch_size > 1:
        return generate_selfplay_games_batched(
            net, device, num_games,
            num_simulations=args.simulations, batch_size=args.selfplay_batch_size,
            max_moves=args.selfplay_max_moves,
        )
    else:
        games_examples = []
        for g in range(num_games):
            n_players = random.choice([2, 3, 4])
            examples = play_one_game(net, device, n_players, num_simulations=args.simulations,
                                     max_moves=args.selfplay_max_moves)
            games_examples.append(examples)
        return games_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--games-per-iter", type=int, default=None)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--selfplay-batch-size", type=int, default=None,
                         help="number of self-play games run concurrently, batching their MCTS "
                              "leaf evaluations into one network call per round; 1 disables "
                              "batching and uses the original single-game path (python backend only)")
    parser.add_argument("--selfplay-backend", choices=["rust", "python"], default="rust",
                         help="rust: colourwars_rs engine+MCTS (5.5x faster, correctness-verified "
                              "against the python engine across 700K+ plies). python: original "
                              "pure-Python path, kept for fallback/debugging.")
    parser.add_argument("--selfplay-max-moves", type=int, default=None,
                        help="total-ply hard safety cap; defaults to the active regime value")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-decay-gamma", type=float, default=1.0,
                         help="multiplicative LR decay factor per --lr-decay-every iterations - "
                              "see lr_for_iteration. Default 1.0 is a no-op (decay OFF); must be "
                              "set below 1.0 explicitly to enable it, same reasoning as "
                              "--eval-simulations' now-fixed silent-default incident.")
    parser.add_argument("--lr-decay-every", type=int, default=10,
                         help="iterations per decay step (only matters if --lr-decay-gamma < 1.0)")
    parser.add_argument("--lr-decay-start-iteration", type=int, default=0,
                         help="global iteration number decay is computed relative to - pass the "
                              "actual boundary iteration explicitly (e.g. 41) so the schedule's "
                              "origin is a fixed constant, not something that silently shifts on "
                              "a future --start-iteration for an unrelated resume")
    parser.add_argument("--symmetry-augment", action="store_true",
                         help="train on a uniformly random D4 symmetry of each example every "
                              "epoch (see ReplayDataset) instead of always its original "
                              "orientation. Off by default - opt in explicitly.")
    parser.add_argument("--replay-buffer-games", type=int, default=None,
                         help="max self-play GAMES worth of examples kept in the replay buffer")
    parser.add_argument("--eval-games", type=int, default=100,
                         help="game count for the DIAGNOSTIC-ONLY vs-random check "
                              "(win_rate_vs_random) - logged but does not control promotion")
    parser.add_argument("--eval-openings", type=int, default=100,
                         help="the actual promotion-gating metric: this many distinct 2-player "
                              "openings, each played twice with the candidate in both seats "
                              "(so up to 2x this many games total) - see evaluate_vs_checkpoint_2p_paired. "
                              "2p-only and paired because free-for-all parity isn't 50% and "
                              "seat/first-player advantage otherwise dominates the variance")
    parser.add_argument("--opening-plies", type=int, default=8,
                         help="how many opening moves (per paired-eval game) are sampled at "
                              "--opening-temperature before play goes fully greedy")
    parser.add_argument("--opening-temperature", type=float, default=0.5,
                         help="move-selection temperature for the first --opening-plies moves of "
                              "each paired-eval opening (KataGo's gating protocol: temperature for "
                              "position diversity, root Dirichlet noise OFF since that would degrade "
                              "search quality itself rather than just diversify positions)")
    parser.add_argument("--eval-simulations", type=int, default=100,
                         help="MCTS sims/move for evaluation games. Was 20 by default - too far "
                              "below --simulations (100, what self-play and thus promotion is "
                              "actually meant to measure): a network can look flat at 20 sims and "
                              "strong at 100, so grading at 20 measures a different thing than what "
                              "gets deployed. Raised to match, even though eval still uses the "
                              "slower Python single-game MCTS (evaluate.py wasn't part of the Rust "
                              "port) - 200 games/iteration at 100 sims is still small next to 1500 "
                              "self-play games/iteration.")
    parser.add_argument("--eval-max-moves", type=int, default=None,
                         help="ply cap per paired-eval game before it's scored as a 0.5/0.5 draw "
                              "(engine-tournament adjudication convention - never discarded, so the "
                              "denominator can't silently shrink with however many games grind out)")
    # Default flipped python -> rust on 2026-12-11, which is the explicit
    # decision the previous help text here said it was waiting for. The
    # condition it named has been met twice: compare_rust_eval.py was run at
    # the iteration-44 switch (30 openings/60 games, iter_36 vs iter_29 -
    # which found and fixed the real seat-ordering bug in e685425, then
    # scored 58/60 final-position and 59/60 decided-vs-capped agreement with
    # a 0.8% win-rate delta), and again on 2026-12-11 under cap-1200
    # semantics on the G3-vs-G1 pair (see RUST_EVAL_PARITY.md).
    #
    # This aligns the default with what has actually been running since
    # iteration 44 - every official cap-1200 evaluation passed rust
    # explicitly, and training_log.jsonl carries the harness_boundary marker
    # for that switch. So this changes no result that has already been
    # measured; it stops the default from contradicting the practice.
    #
    # evaluate_vs_checkpoint_2p_paired's own eval_backend parameter stays
    # "python" deliberately, and the two are now different on purpose:
    # test_cap1200_regime monkeypatches _play_paired_2p_games (the python
    # backend function), so flipping the library default would route tests
    # past their own fixtures. Every production caller passes it explicitly.
    parser.add_argument("--eval-backend", choices=["rust", "python"], default="rust",
                         help="rust (default): colourwars_rs batched paired-eval engine+MCTS, the "
                              "same Rust backend self-play uses - what every official cap-1200 "
                              "evaluation has used since iteration 44, and several times faster at "
                              "real evaluation sizes (4.5x at 20 games, still improving at 40, since "
                              "it batches concurrent games into each forward pass). python: the "
                              "original pure-Python single-game MCTS path, kept as the reference "
                              "implementation compare_rust_eval.py validates against - still correct, "
                              "just slow (~5 hours per gate at eval_simulations=100). Eval directly "
                              "gates promotion, so if you change this mid-run, write a "
                              "harness_boundary marker: results either side of a backend change are "
                              "not directly comparable.")
    parser.add_argument("--eval-batch-size", type=int, default=64,
                         help="--eval-backend rust only: concurrent games per MCTS round")
    # Opt-in and off by default, same convention as --symmetry-augment and
    # --lr-decay-gamma: every result this project has recorded was produced
    # under "none", and a changed default silently taking effect on a run
    # nobody relaunched with it in mind has bitten this codebase before.
    parser.add_argument("--value-loss-mask", choices=list(VALUE_LOSS_MASK_CHOICES), default="none",
                         help="what the value MSE is averaged over. none (default): all MAX_PLAYERS "
                              "slots, including the ones an n-player target never writes - in a "
                              "pure-2p run that makes half the value objective 'predict zero for two "
                              "slots that are always zero'. live: the live slots only, which both "
                              "drops that and doubles the weight on real value signal. See "
                              "G4_PREREGISTRATION.md.")
    parser.add_argument("--value-loss-scale", type=float, default=1.0,
                         help="multiplier on the value term. With --value-loss-mask live, 0.5 "
                              "restores the per-live-slot weight 'none' had, so removing the "
                              "dead-slot objective can be measured separately from reweighting it.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-iteration", type=int, default=1,
                         help="iteration number to label this run's first iteration as - use when "
                              "resuming into an existing training_log.jsonl/checkpoints dir so "
                              "numbering (and the stagnation-detection window, which reads "
                              "training_log.jsonl directly) stays continuous instead of restarting "
                              "at 1 and colliding with existing iter_N.pt files")
    parser.add_argument("--prefill-games", type=int, default=0,
                         help="generate this many extra self-play games from the new run's root model (mixed 2/3/4p, "
                              "same as any other self-play round) and seed the replay buffer with "
                              "them before the first iteration, instead of waiting several "
                              "iterations for it to fill back up on its own after a fresh process "
                              "start or a revert-to-best. Typically pass "
                              "replay-buffer-games minus games-per-iter, so combined with the "
                              "first iteration's own games the buffer is already at capacity.")
    parser.add_argument("--experiment-root", default=os.path.join(CHECKPOINT_DIR, "experiment_v1"))
    parser.add_argument("--run-id", default=None, help="new-run identity; generated when omitted")
    parser.add_argument("--resume-from", default=None,
                        help="explicit immutable model id/path/alias to branch from; unlike --resume this is explicit")
    parser.add_argument("--import-legacy-root", default=None,
                        help="weight-only historical checkpoint to establish as an ancestry-unknown root")
    parser.add_argument("--max-eval-cap-rate", type=float, default=DEFAULT_MAX_CAP_RATE)
    parser.add_argument("--eval-bootstrap-samples", type=int, default=10000)
    parser.add_argument("--eval-confidence", type=float, default=0.95)
    parser.add_argument("--promotion-practical-margin", type=float, default=0.0)
    parser.add_argument("--allow-nondeterministic", action="store_true",
                        help="opt out of deterministic PyTorch algorithms (recorded; weakens crash equivalence)")
    parser.add_argument("--allow-cap-mismatch", action="store_true",
                        help="research-only: permit different self-play/evaluation caps and record the mismatch")
    parser.add_argument("--stop-after-selfplay", action="store_true",
                        help="smoke-test hook: exit after the immutable self-play segment is saved")
    parser.add_argument("--non-promotional", action="store_true",
                        help="smoke/diagnostic run: evaluate and record, but never update evaluation_champion")
    args = parser.parse_args()

    explicit_args = {
        name for name, flag in (("games_per_iter", "--games-per-iter"),
                                ("replay_buffer_games", "--replay-buffer-games"),
                                ("selfplay_batch_size", "--selfplay-batch-size"),
                                ("selfplay_max_moves", "--selfplay-max-moves"),
                                ("eval_max_moves", "--eval-max-moves"))
        if any(x == flag or x.startswith(flag + "=") for x in sys.argv[1:])
    }
    # Generic defaults remain available for unrelated fresh/diagnostic runs.
    # A configured G-series resume replaces these from its immutable branch record.
    if args.games_per_iter is None: args.games_per_iter = 20
    if args.replay_buffer_games is None: args.replay_buffer_games = 200
    if args.selfplay_batch_size is None: args.selfplay_batch_size = 32

    explicit_selfplay_cap = any(x == "--selfplay-max-moves" or x.startswith("--selfplay-max-moves=") for x in sys.argv)
    explicit_evaluation_cap = any(x == "--eval-max-moves" or x.startswith("--eval-max-moves=") for x in sys.argv)
    if args.selfplay_max_moves is None: args.selfplay_max_moves = HARD_MOVE_CAP_DEFAULT
    if args.eval_max_moves is None: args.eval_max_moves = HARD_MOVE_CAP_DEFAULT
    args.game_termination_semantics = GAME_TERMINATION_SEMANTICS
    args.evaluation_semantics = EVALUATION_SEMANTICS_VERSION
    args.training_regime = CAP1200_TRAINING_REGIME
    validate_official_caps(args.selfplay_max_moves, args.eval_max_moves, args.allow_cap_mismatch)

    if sum(bool(x) for x in (args.resume, args.resume_from, args.import_legacy_root)) > 1:
        parser.error("choose only one of --resume, --resume-from, or --import-legacy-root")
    if not args.allow_nondeterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(not args.allow_nondeterministic)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    store = ExperimentStore(args.experiment_root)
    repo_root = Path(__file__).resolve().parents[2]
    net = ColourWarsNet().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)

    training_keys = ("epochs", "batch_size", "lr", "lr_decay_gamma", "lr_decay_every",
                     "lr_decay_start_iteration", "symmetry_augment", "replay_buffer_games",
                     "allow_nondeterministic", "value_loss_mask", "value_loss_scale")
    selfplay_keys = ("games_per_iter", "simulations", "selfplay_batch_size", "selfplay_backend", "seed",
                     "selfplay_max_moves", "game_termination_semantics", "training_regime")
    evaluation_keys = ("eval_games", "eval_openings", "opening_plies", "opening_temperature",
                       "eval_simulations", "eval_max_moves", "eval_backend", "eval_batch_size",
                       "evaluation_semantics", "game_termination_semantics",
                       "max_eval_cap_rate", "eval_bootstrap_samples", "eval_confidence",
                       "promotion_practical_margin")
    def selected(keys): return {k: getattr(args, k) for k in keys}
    def identity(bundle): return {
        "model_id": bundle["model_id"], "model_content_hash": bundle["model_content_hash"],
        "checkpoint_content_hash": bundle["checkpoint_content_hash"], "run_id": bundle["run_id"],
        "learner_generation": bundle["learner_generation"],
    }

    current = None
    if args.resume:
        current = store.load_checkpoint("learner_latest", map_location=device)
        args.run_id = current["run_id"]
        saved_sp_cap = current["selfplay_config"].get("selfplay_max_moves")
        saved_ev_cap = current.get("evaluation_config", {}).get("eval_max_moves")
        saved_term = current.get("game_termination_semantics")
        if saved_sp_cap is None or saved_ev_cap is None or saved_term is None:
            raise RuntimeError("checkpoint predates explicit cap semantics; create an explicit new regime branch")
        validate_resume_cap_request(explicit=explicit_selfplay_cap, requested=args.selfplay_max_moves,
                                    saved=saved_sp_cap, name="selfplay_max_moves")
        validate_resume_cap_request(explicit=explicit_evaluation_cap, requested=args.eval_max_moves,
                                    saved=saved_ev_cap, name="evaluation_max_moves")
        # Continuation restores the recorded recipe; CLI defaults cannot silently change it.
        for key, value in {**current["training_config"], **current["selfplay_config"],
                           **current.get("evaluation_config", {})}.items():
            if hasattr(args, key): setattr(args, key, value)
        run_state = store.load_run_state(args.run_id)
        branch_config = None
        if run_state and run_state.get("branch_config"):
            branch_config = load_branch_config(Path(run_state["branch_config"]))
            if branch_config["configuration_hash"] != run_state.get("branch_config_hash"):
                raise ValueError("run state points to the wrong immutable branch configuration")
            apply_authoritative_config(args, branch_config, explicit_args)
        validate_official_caps(args.selfplay_max_moves, args.eval_max_moves, args.allow_cap_mismatch)
        torch.use_deterministic_algorithms(not args.allow_nondeterministic)
        load_into_training(current, net, optimizer)
        print(f"Resuming learner_latest {current['model_id']} generation {current['learner_generation']}")
    elif args.resume_from:
        source = store.load_checkpoint(args.resume_from, map_location=device)
        load_into_training(source, net, optimizer)
        args.run_id = args.run_id or f"run-{uuid.uuid4().hex}"
        store.save_run_state({"run_id": args.run_id, "next_attempt_id": 1, "active_attempt": None,
                              "branched_from_model_id": source["model_id"]})
        # Give the branch its own resumable root identity. Reusing the source
        # bundle directly would retain its old run_id, making a crash before
        # the first candidate impossible to resume into this new run.
        current = make_checkpoint_bundle(
            net=net, optimizer=optimizer, run_id=args.run_id, attempt_id=0, learner_generation=0,
            parent=source, training_config=selected(training_keys), selfplay_config=selected(selfplay_keys),
            evaluation_config=selected(evaluation_keys), replay=list(source["replay"]),
            replay_metadata=dict(source["replay_metadata"]), repo_root=repo_root,
        )
        store.save_checkpoint(current)
        store.update_alias("learner_latest", current)
        store.update_alias("evaluation_champion", current)
        print(f"Explicit branch {args.run_id} root {current['model_id']} from {source['model_id']}")
    else:
        legacy_source = None
        if (store.aliases / "learner_latest.json").exists():
            raise RuntimeError("experiment store already has learner_latest; use --resume, --resume-from, or a new --experiment-root")
        if args.import_legacy_root:
            weights, legacy_source = load_legacy_weights(args.import_legacy_root, map_location=device)
            net.load_state_dict(weights)
        args.run_id = args.run_id or f"run-{uuid.uuid4().hex}"
        if store.load_run_state(args.run_id) is not None:
            raise FileExistsError(f"run_id already exists: {args.run_id}")
        store.save_run_state({"run_id": args.run_id, "next_attempt_id": 1, "active_attempt": None})
        root_model_id = f"m-{uuid.uuid4().hex}"
        initial_replay = []
        initial_replay_meta = {"schema_version": 1, "game_count": 0, "segments": []}
        if args.prefill_games > 0:
            prefill_path = store.selfplay / args.run_id / "prefill.pt"
            before = capture_rng_state()
            games = generate_selfplay(net, device, args, args.prefill_games,
                                      seed=args.seed * 1_000_003 + 999_983)
            segment = {"schema_version": 1, "run_id": args.run_id, "attempt_id": 0,
                       "source_model_id": root_model_id, "games": games,
                       "rng_before": before, "rng_after": capture_rng_state()}
            atomic_torch_write(prefill_path, segment)
            initial_replay = [{"source_model_id": root_model_id, "attempt_id": 0,
                               "segment": str(prefill_path), "game_index": gi,
                               "examples": game} for gi, game in enumerate(games)]
            initial_replay = initial_replay[-args.replay_buffer_games:]
            initial_replay_meta = {"schema_version": 1, "game_count": len(initial_replay),
                                   "segments": [str(prefill_path)]}
        current = make_checkpoint_bundle(
            net=net, optimizer=optimizer, run_id=args.run_id, attempt_id=0, learner_generation=0,
            parent=None, training_config=selected(training_keys), selfplay_config=selected(selfplay_keys),
            evaluation_config=selected(evaluation_keys),
            replay=initial_replay, replay_metadata=initial_replay_meta,
            repo_root=repo_root, legacy_source=legacy_source, model_id=root_model_id,
        )
        store.save_checkpoint(current)
        for role in ("learner_latest", "evaluation_champion", "production"):
            store.update_alias(role, current)
        print(f"Created new run {args.run_id}, root model {current['model_id']}")

    replay_buffer = store.materialize_replay(current)
    replay_meta = dict(current["replay_metadata"])
    best_elo = INITIAL_ELO

    for i in range(args.iterations):
        run_state = store.load_run_state(args.run_id)
        active = run_state.get("active_attempt") if run_state else None
        if active is None:
            attempt_id = store.reserve_attempt(args.run_id)
            generation_number = int(run_state.get("next_generation_number", current["learner_generation"] + 1))
            schedule_iteration = int(run_state.get("next_schedule_iteration", generation_number))
            legacy_iteration = (
                args.start_iteration + i if args.start_iteration != 1
                else current["learner_generation"] + 1
            )
            active = {"attempt_id": attempt_id, "stage": "reserved", "parent_model_id": current["model_id"],
                      "learner_generation": current["learner_generation"] + 1,
                      "generation_number": generation_number,
                      "generation_label": generation_label(generation_number),
                      "parent_generation_label": current.get("generation_label") or "I52",
                      "schedule_iteration": schedule_iteration,
                      "legacy_iteration": legacy_iteration, "started_at": time.time()}
            store.set_attempt_stage(args.run_id, active)
        else:
            attempt_id = active["attempt_id"]
            if "parent_model_id" not in active:  # crash between reservation and stage-detail write
                active.update({"parent_model_id": current["model_id"],
                               "learner_generation": current["learner_generation"] + 1,
                               "generation_number": run_state.get("next_generation_number", 1),
                               "generation_label": generation_label(run_state.get("next_generation_number", 1)),
                               "parent_generation_label": current.get("generation_label") or "I52",
                               "schedule_iteration": run_state.get("next_schedule_iteration", 53),
                               "legacy_iteration": current["learner_generation"] + 1,
                               "started_at": time.time()})
                store.set_attempt_stage(args.run_id, active)
            print(f"Recovering attempt {attempt_id} from stage {active['stage']}")
        iteration = active.get("legacy_iteration", args.start_iteration + i)
        schedule_iteration = active.get("schedule_iteration", iteration)
        t0 = time.time()

        print(f"\n=== Iteration {iteration} ({i + 1}/{args.iterations} this run) ===")

        print(f"Generating {args.games_per_iter} self-play games "
              f"({args.simulations} MCTS sims/move, batch size {args.selfplay_batch_size}, "
              f"backend={args.selfplay_backend})...")
        segment_path = store.selfplay / args.run_id / f"attempt-{attempt_id}.pt"
        if active["stage"] == "reserved":
            if segment_path.exists():
                segment = torch.load(segment_path, map_location="cpu", weights_only=False)
                if segment["attempt_id"] != attempt_id or segment["source_model_id"] != active["parent_model_id"]:
                    raise ValueError("existing self-play segment identity mismatch")
                games_examples = segment["games"]
            else:
                pre_rng = capture_rng_state()
                games_examples = generate_selfplay(net, device, args, args.games_per_iter,
                                                   seed=args.seed * 1_000_003 + attempt_id)
                segment = {"schema_version": 1, "run_id": args.run_id, "attempt_id": attempt_id,
                           "source_model_id": active["parent_model_id"], "games": games_examples,
                           "rng_before": pre_rng, "rng_after": capture_rng_state(),
                           "selfplay_summary": summarize_selfplay_games(games_examples, args.selfplay_max_moves)}
                atomic_torch_write(segment_path, segment)
                atomic_json_write(store.runs / args.run_id / "events" / f"attempt-{attempt_id}-selfplay.json",
                                  segment["selfplay_summary"])
            active.update({"stage": "selfplay_saved", "selfplay_segment": str(segment_path)})
            store.set_attempt_stage(args.run_id, active)
            if args.stop_after_selfplay:
                print("Stopping after selfplay_saved as explicitly requested; resume is idempotent.")
                return
        else:
            segment = torch.load(active["selfplay_segment"], map_location="cpu", weights_only=False)
            games_examples = segment["games"]
            if active["stage"] == "selfplay_saved": restore_rng_state(segment["rng_after"])
        if active["stage"] in ("selfplay_saved", "training") and not any(
            game.get("attempt_id") == attempt_id for game in replay_buffer
        ):
            restore_rng_state(segment["rng_after"])
            replay_buffer.extend({"source_model_id": active["parent_model_id"], "attempt_id": attempt_id,
                                  "segment": str(segment_path), "game_index": gi,
                                  "examples": game} for gi, game in enumerate(games_examples))
            replay_buffer = replay_buffer[-args.replay_buffer_games:]
            replay_meta = {"schema_version": 1, "game_count": len(replay_buffer),
                           "segments": sorted(set(replay_meta.get("segments", []) + [str(segment_path)]))}
            active["stage"] = "training"
            store.set_attempt_stage(args.run_id, active)

        flat_examples = [ex for game in replay_buffer for ex in game["examples"]]
        print(f"Self-play done in {time.time() - t0:.1f}s. "
              f"Replay buffer: {len(replay_buffer)} games, {len(flat_examples)} examples.")

        dataset = ReplayDataset(flat_examples, symmetry_augment=args.symmetry_augment)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        effective_lr = lr_for_iteration(
            args.lr, schedule_iteration, args.lr_decay_start_iteration, args.lr_decay_every, args.lr_decay_gamma
        )
        for pg in optimizer.param_groups:
            pg["lr"] = effective_lr
        print(f"Learning rate this iteration: {effective_lr:.2e} (base {args.lr:.2e}, "
              f"gamma={args.lr_decay_gamma}, every={args.lr_decay_every}, "
              f"decay_start={args.lr_decay_start_iteration}, symmetry_augment={args.symmetry_augment})")

        recovered_candidate = store.find_attempt_checkpoint(args.run_id, attempt_id) if active["stage"] == "training" else None
        if recovered_candidate is not None:
            candidate = recovered_candidate
            stats = candidate["training_metrics"]
            active.update({"stage": "candidate_saved", "candidate_model_id": candidate["model_id"],
                           "candidate_path": str(store.model_path(candidate["model_id"])), "stats": stats})
            store.set_attempt_stage(args.run_id, active)
            store.update_alias("learner_latest", candidate)
        elif active["stage"] == "training":
            t1 = time.time()
            epoch_metrics = []
            for epoch in range(args.epochs):
                epoch_started = time.time()
                stats = train_epoch(net, loader, optimizer, device,
                                    value_loss_mask=args.value_loss_mask,
                                    value_loss_scale=args.value_loss_scale)
                stats.update({"epoch": epoch + 1, "runtime_sec": time.time() - epoch_started,
                              "learning_rate": effective_lr})
                epoch_metrics.append(dict(stats))
                print(f"  epoch {epoch + 1}/{args.epochs}: policy_loss={stats['policy_loss']:.4f} value_loss={stats['value_loss']:.4f}")
            stats = {**stats, "epochs": epoch_metrics, "training_runtime_sec": time.time() - t1}
            candidate = make_checkpoint_bundle(
                net=net, optimizer=optimizer, run_id=args.run_id, attempt_id=attempt_id,
                learner_generation=active["learner_generation"], parent=current,
                training_config=selected(training_keys), selfplay_config=selected(selfplay_keys),
                evaluation_config=selected(evaluation_keys),
                replay=replay_buffer, replay_metadata=replay_meta, repo_root=repo_root,
                training_metrics=stats,
                generation_number=active.get("generation_number"),
                generation_label=active.get("generation_label"),
                parent_generation_label=active.get("parent_generation_label"),
                naming_series=run_state.get("naming_series"),
                schedule_iteration=schedule_iteration,
            )
            candidate_path = store.save_checkpoint(candidate)
            active.update({"stage": "candidate_saved", "candidate_model_id": candidate["model_id"],
                           "candidate_path": str(candidate_path), "stats": stats})
            store.set_attempt_stage(args.run_id, active)
            store.update_alias("learner_latest", candidate)
            print(f"Training done in {time.time() - t1:.1f}s; immutable candidate {candidate['model_id']}")
        else:
            candidate = store.load_checkpoint(active["candidate_model_id"], map_location=device)
            load_into_training(candidate, net, optimizer)
            replay_buffer = store.materialize_replay(candidate)
            replay_meta = dict(candidate["replay_metadata"])
            stats = active["stats"]

        t2 = time.time()
        print(f"Evaluating candidate vs previous best - GATING metric "
              f"({args.eval_openings} paired 2p openings, up to {2 * args.eval_openings} games, "
              f"{args.opening_plies} plies @ T={args.opening_temperature} then greedy, "
              f"{args.eval_simulations} sims/move, eval_backend={args.eval_backend})...")
        champion = store.load_checkpoint("evaluation_champion", map_location=device)
        opening_path = store.evaluations / args.run_id / f"attempt-{attempt_id}-openings.json"
        result_path = store.evaluations / args.run_id / f"attempt-{attempt_id}-result.json"
        evaluation_id = active.get("evaluation_id") or f"eval-{uuid.uuid4().hex}"
        learner_rng_state = candidate["rng_state"]
        if active["stage"] == "candidate_saved":
            if opening_path.exists():
                manifest = json.loads(opening_path.read_text())
                if manifest["seed_state_source"] != candidate["model_id"]:
                    raise ValueError("existing opening manifest model identity mismatch")
                evaluation_id = manifest["evaluation_id"]
            else:
                openings = _generate_distinct_random_openings(args.eval_openings, args.opening_plies)
                atomic_json_write(opening_path, {"schema_version": 2, "evaluation_id": evaluation_id,
                                                 "promotion_eligible": not args.non_promotional,
                                                 "seed_state_source": candidate["model_id"],
                                                 "evaluation_semantics": args.evaluation_semantics,
                                                 "game_termination_semantics": args.game_termination_semantics,
                                                 "evaluation_max_moves": args.eval_max_moves,
                                                 "openings": openings})
            active.update({"stage": "opening_manifest_saved", "evaluation_id": evaluation_id,
                           "opening_manifest": str(opening_path)})
            store.set_attempt_stage(args.run_id, active)
        openings = json.loads(opening_path.read_text())["openings"]
        try:
            if active["stage"] == "opening_manifest_saved":
                if result_path.exists():
                    gating_result = json.loads(result_path.read_text())
                    if gating_result.get("evaluation_id") != evaluation_id:
                        raise ValueError("existing evaluation result identity mismatch")
                else:
                    gating_result = evaluate_vs_checkpoint_2p_paired(
                        net, str(store.model_path(champion["model_id"])), device,
                        num_openings=args.eval_openings, num_simulations=args.eval_simulations,
                        opening_plies=args.opening_plies, opening_temperature=args.opening_temperature,
                        max_moves=args.eval_max_moves,
                        eval_backend=args.eval_backend, eval_batch_size=args.eval_batch_size,
                        openings=openings, bootstrap_seed=args.seed * 1_000_003 + attempt_id,
                        bootstrap_samples=args.eval_bootstrap_samples, confidence=args.eval_confidence,
                        max_cap_rate=args.max_eval_cap_rate, practical_margin=args.promotion_practical_margin,
                        candidate_identity=identity(candidate), opponent_identity=identity(champion),
                        raise_on_legacy_distinctness=False,
                    )
                    gating_result["evaluation_id"] = evaluation_id
                    gating_result["promotion_eligible"] = not args.non_promotional
                    atomic_json_write(result_path, gating_result)
                active.update({"stage": "evaluation_saved", "evaluation_result": str(result_path)})
                store.set_attempt_stage(args.run_id, active)
            else:
                gating_result = json.loads(result_path.read_text())
        except EvalDistinctnessError as e:
            # The gate refused to report a win rate - that's correct
            # behaviour, not a crash to propagate. e.result is the full
            # partial breakdown computed before the check failed (every
            # game that was actually played, with its own canonical_key) -
            # persist it through the SAME write_eval_breakdown path a
            # healthy gate uses, so this iteration is auditable the same
            # way any other is, not a black box. This iteration then gets
            # NO promotion decision and NO Elo entry - it is explicitly
            # "gated": false in the log, never "promoted": false, since
            # those mean completely different things (a gate that ran and
            # said no, vs a gate that never rendered a verdict at all) and
            # must not be conflated by anything reading the log later.
            failed_result = dict(e.result)
            failed_result.update({"evaluation_id": evaluation_id, "candidate_identity": identity(candidate),
                                  "opponent_identity": identity(champion), "status": "inconclusive"})
            atomic_json_write(result_path, failed_result)
            breakdown_path = str(result_path)
            gate_error_message = (
                f"Iteration {iteration}: eval gate REFUSED to report a win rate - {e} "
                f"Full per-opening breakdown (including every played game's canonical_key) "
                f"persisted to {breakdown_path} for audit. This iteration is UNGATED: no "
                f"promotion decision, no Elo entry. Self-play continues to the next iteration "
                f"from the current (untested-this-round) network as normal - it was never "
                f"gated on this result to begin with."
            )
            print(f"\n*** {gate_error_message} ***\n")
            iter_time = time.time() - t0
            atomic_json_write(store.runs / args.run_id / "events" / f"{evaluation_id}.json", {
                "run_id": args.run_id, "attempt_id": attempt_id, "evaluation_id": evaluation_id,
                "model_id": candidate["model_id"], "parent_model_id": candidate["parent_model_id"],
                "iteration": iteration,
                "timestamp": time.time(),
                "games": args.games_per_iter,
                "examples_in_buffer": len(flat_examples),
                "policy_loss": stats["policy_loss"],
                "value_loss": stats["value_loss"],
                "gating_harness": "2p_paired_v1",
                "gated": False,
                "gate_error": str(e),
                "eval_breakdown_path": breakdown_path,
                "iter_time_sec": iter_time,
                # Carried forward unchanged (best.pt itself is untouched by
                # an ungated iteration) so a resumed process's best_elo
                # bootstrap (see the `for record in reversed(read_log())`
                # scan below main's loop) finds a value on the very last
                # record instead of needing to skip back further.
                "best_elo": best_elo,
            })
            print(f"Iteration total time: {iter_time:.1f}s")
            active.update({"stage": "complete", "evaluation_id": evaluation_id})
            store.set_attempt_stage(args.run_id, None)
            current = candidate
            restore_rng_state(learner_rng_state)
            continue

        win_rate_vs_best = gating_result["win_rate"]
        gating_decisive = gating_result["wins"] + gating_result["losses"]
        gating_drawn_at_cap = gating_result["draws"]
        # Every draw in this harness IS a dropout - the game only has one
        # real ending (elimination); a draw here means max_moves was hit
        # without one, never a game-rules tie. A rising rate here is the
        # earliest sign the ply cap is distorting results before it shows
        # up as a weird win rate - see the 2026-08-30 iteration-37-40
        # investigation, where this was invisible until computed by hand.
        gating_dropout_rate = gating_drawn_at_cap / gating_result["attempted"] if gating_result["attempted"] else 0.0
        print(f"Candidate win rate vs previous best (2p paired, gating): {win_rate_vs_best:.1%} "
              f"({gating_result['wins']}W/{gating_result['draws']}D/{gating_result['losses']}L "
              f"of {gating_result['attempted']} attempted, draws scored 0.5 each)")
        print(f"Gating dropout: {gating_drawn_at_cap} of {gating_result['attempted']} attempted "
              f"hit max_moves without a decision ({gating_dropout_rate:.1%}), {gating_decisive} decisive")
        # First-class health metric alongside the dropout rate above - see
        # the 2026-08-31 investigation, where the old MCTS-sampled openings
        # looked like 100 independent games but had collapsed to ~12 real
        # distinct positions by move 20. evaluate_vs_checkpoint_2p_paired
        # already raises rather than returning a result if this collapses
        # (see MIN_DISTINCTNESS_RATIO), so reaching this line means both
        # ratios are healthy - logged anyway so the trend is visible over
        # time, not just the pass/fail at each gate.
        gating_mid20_reached = gating_result["games_reaching_mid20"]
        gating_mid20_ratio = (
            gating_result["distinct_at_mid20"] / gating_mid20_reached if gating_mid20_reached else 1.0
        )
        gating_final_ratio = (
            gating_result["distinct_final"] / gating_result["attempted"] if gating_result["attempted"] else 1.0
        )
        print(f"Gating distinctness: {gating_result['distinct_at_mid20']} of {gating_mid20_reached} "
              f"played games distinct at move 20 ({gating_mid20_ratio:.1%}), "
              f"{gating_result['distinct_final']} of {gating_result['attempted']} distinct at final "
              f"position ({gating_final_ratio:.1%})")

        # The immutable-ID evaluation result above is authoritative. Historical
        # eval_breakdown_iterN.json files are intentionally never overwritten.

        win_rate_vs_random = evaluate_vs_random(
            net, device, num_games=args.eval_games, num_simulations=args.eval_simulations,
            max_moves=args.eval_max_moves,
        )
        print(f"Candidate win rate vs random baseline: {win_rate_vs_random:.1%}")
        print(f"Eval done in {time.time() - t2:.1f}s.")

        # Elo is purely a reporting metric here - it does not affect promoted
        # below, which is still decided by the win-rate threshold alone. Uses
        # the 2p-paired rate, matching the symmetric-match assumption the
        # win_rate_to_elo_diff formula is derived from - a free-for-all rate
        # would give a meaningless Elo gap (see the removed
        # evaluate_vs_checkpoint's own docstring: at exact parity a
        # 2/3/4-blended rate's baseline is 1/num_players, not 50%).
        candidate_elo = best_elo + win_rate_to_elo_diff(win_rate_vs_best)
        print(f"Candidate Elo estimate: {candidate_elo:.0f} (evaluation_champion is {best_elo:.0f})")

        gate = gating_result["gate"]
        gate_would_promote = bool(gate["promoted"])
        promoted = gate_would_promote and not args.non_promotional
        if promoted:
            print("Candidate is statistically stronger on the healthy paired gate -> "
                  "updating evaluation_champion (production remains unchanged)")
            store.update_alias("evaluation_champion", candidate)
            best_elo = candidate_elo
        else:
            print(f"Gate status={gate['status']} (CI={gate['confidence_interval']}, "
                  f"cap_rate={gate['cap_rate']:.1%}); learner_latest remains this candidate, no revert.")

        iter_time = time.time() - t0
        print(f"Iteration total time: {iter_time:.1f}s")

        record = {
            "run_id": args.run_id, "attempt_id": attempt_id,
            "learner_generation": candidate["learner_generation"],
            "model_id": candidate["model_id"], "model_content_hash": candidate["model_content_hash"],
            "parent_model_id": candidate["parent_model_id"], "evaluation_id": evaluation_id,
            "iteration": iteration,
            "promotion_eligible": not args.non_promotional,
            "gate_would_promote": gate_would_promote,
            "timestamp": time.time(),
            "games": args.games_per_iter,
            "examples_in_buffer": len(flat_examples),
            "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"],
            # Explicit, unambiguous marker for export_weights.py's
            # is_measured_on_fixed_harness() - added instead of relying on
            # incidental field presence (the old check inferred this from
            # win_rate_vs_best_multiplayer existing, which broke once that
            # field stopped being written here; see this commit).
            "gating_harness": gate["gate_version"], "evaluation_status": gate["status"],
            "evaluation_health": gate["health_status"], "paired_confidence_interval": gate["confidence_interval"],
            "win_rate_vs_best": win_rate_vs_best,
            "win_rate_vs_best_wins": gating_result["wins"],
            "win_rate_vs_best_draws": gating_result["draws"],
            "win_rate_vs_best_losses": gating_result["losses"],
            "win_rate_vs_best_attempted": gating_result["attempted"],
            # Top-level, not just inside eval_breakdown_iterN.json - the
            # point is being visible on a plain log read, without opening a
            # second file. drawn_at_cap duplicates win_rate_vs_best_draws
            # under an unambiguous name (every draw here IS a dropout - see
            # the print above) rather than replacing it, so nothing that
            # already reads win_rate_vs_best_draws breaks.
            "win_rate_vs_best_decisive": gating_decisive,
            "win_rate_vs_best_drawn_at_cap": gating_drawn_at_cap,
            "win_rate_vs_best_dropout_rate": gating_dropout_rate,
            # Played-game distinctness health metrics - see the print above
            # and evaluate_vs_checkpoint_2p_paired's docstring. Reaching
            # this line means both ratios already cleared MIN_DISTINCTNESS_
            # RATIO (the function raises otherwise); logged for trend
            # visibility, not as a second enforcement point.
            "win_rate_vs_best_distinct_opening_count": gating_result["distinct_opening_count"],
            "win_rate_vs_best_distinct_at_mid20": gating_result["distinct_at_mid20"],
            "win_rate_vs_best_games_reaching_mid20": gating_mid20_reached,
            "win_rate_vs_best_distinct_final": gating_result["distinct_final"],
            "win_rate_vs_random": win_rate_vs_random,
            "promoted": promoted,
            "iter_time_sec": iter_time,
            "elo": candidate_elo,
            "best_elo": best_elo,
        }
        atomic_json_write(store.runs / args.run_id / "events" / f"{evaluation_id}.json", record)
        current = candidate
        active.update({"stage": "complete", "promoted": promoted})
        completed_state = store.load_run_state(args.run_id)
        if completed_state.get("naming_series") == "G":
            completed_state["next_generation_number"] = active["generation_number"] + 1
            completed_state["next_schedule_iteration"] = active["schedule_iteration"] + 1
            store.save_run_state(completed_state)
        store.set_attempt_stage(args.run_id, None)
        restore_rng_state(learner_rng_state)

        # Historical training_log.jsonl is legacy/read-only for new-format
        # runs. Immutable-ID events live under runs/<run_id>/events instead.


if __name__ == "__main__":
    main()
