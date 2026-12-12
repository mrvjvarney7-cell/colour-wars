"""Head-to-head evaluation: pits a candidate network's MCTS against either a
uniformly-random move picker or a previously-checkpointed network's MCTS.
Each game seats exactly one "candidate" player against (n-1) opponents of the
other kind, with the candidate's seat randomized, and reports the candidate's
win rate across games (2/3/4-player games mixed).
"""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import torch

from colourwars.board_symmetry import canonical_key
from colourwars.env import ColourWarsEnv
from colourwars.game import COLS, ROWS, Cell
from colourwars.mcts import run_mcts, visit_count_policy
from colourwars.network import ColourWarsNet
from colourwars.regime import (
    EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS, HARD_MOVE_CAP_DEFAULT,
)


def _load_model_state(path, device):
    value = torch.load(path, map_location=device, weights_only=False)
    return value["model_state"] if isinstance(value, dict) and "model_state" in value else value

# How many random-opening attempts to allow per opening actually needed,
# before giving up and raising rather than silently returning fewer than
# asked for. Generous: on a 49-cell board this should be astronomically
# unlikely to matter for any reasonable opening_plies/num_openings - see
# _generate_distinct_random_openings.
MAX_OPENING_ATTEMPTS_PER_OPENING = 50

# Ply at which PLAYED games' distinctness is checked - see
# evaluate_vs_checkpoint_2p_paired's distinctness invariant. 20 is where
# the 2026-08-31 investigation's collapse was most visible (the old MCTS
# sampler: 26 distinct openings at move 8 but only 12 by move 20).
MID_GAME_DISTINCTNESS_CHECKPOINT = 20

# Floor for played-game distinctness (at MID_GAME_DISTINCTNESS_CHECKPOINT
# and at final position) below which evaluate_vs_checkpoint_2p_paired
# refuses to report a win rate. Deliberately conservative, not tuned to a
# hair's width: the 2026-08-31 validation measured a healthy uniform-random
# run at ~99% distinct by move 20, and the broken MCTS-sampled run this
# replaces at 12% distinct. 50% sits far below the former and far above the
# latter, so it catches a real collapse immediately without needing
# precision, and won't fire on ordinary sampling variance in a healthy run.
MIN_DISTINCTNESS_RATIO = 0.5
EVALUATION_GATE_VERSION = "paired-bootstrap-v1"
DEFAULT_MAX_CAP_RATE = 0.35
DEFAULT_BOOTSTRAP_SAMPLES = 10_000


def paired_bootstrap_interval(pair_scores, confidence=0.95, samples=DEFAULT_BOOTSTRAP_SAMPLES, seed=0):
    """Reproducible percentile interval over opening clusters, not games."""
    scores = np.asarray(pair_scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("pair_scores must be a non-empty one-dimensional sequence")
    if not 0 < confidence < 1 or samples < 1:
        raise ValueError("invalid bootstrap confidence/sample count")
    rng = np.random.default_rng(seed)
    means = scores[rng.integers(0, len(scores), size=(samples, len(scores)))].mean(axis=1)
    alpha = 1.0 - confidence
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def _trajectory_hash(opening_actions, search_moves):
    raw = json.dumps(list(opening_actions) + list(search_moves), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def analyse_paired_results(openings_breakdown, *, confidence=0.95,
                           bootstrap_samples=DEFAULT_BOOTSTRAP_SAMPLES,
                           bootstrap_seed=0, max_cap_rate=DEFAULT_MAX_CAP_RATE,
                           practical_margin=0.0):
    """Statistics and gate verdict with one independent unit per opening."""
    games = [g for opening in openings_breakdown for g in opening["games"]]
    pair_scores = [sum(g["candidate_score"] for g in o["games"]) / 2.0 for o in openings_breakdown]
    lower, upper = paired_bootstrap_interval(pair_scores, confidence, bootstrap_samples, bootstrap_seed)
    capped = sum(not g["decided"] for g in games)
    cap_rate = capped / len(games) if games else 0.0
    seats = {}
    for seat in (0, 1):
        sg = [g for g in games if g["candidate_seat"] == seat]
        seats[str(seat)] = {
            "games": len(sg), "score": sum(g["candidate_score"] for g in sg) / len(sg) if sg else 0.0,
            "wins": sum(g["candidate_score"] == 1 for g in sg),
            "draws": sum(g["candidate_score"] == .5 for g in sg),
            "losses": sum(g["candidate_score"] == 0 for g in sg),
        }
    first_scores = []
    for g in games:
        if g["candidate_score"] == .5:
            first_scores.append(.5)
        else:
            first_won = (g["candidate_seat"] == 0 and g["candidate_score"] == 1) or (
                g["candidate_seat"] == 1 and g["candidate_score"] == 0)
            first_scores.append(1.0 if first_won else 0.0)
    trajectory_hashes = [g.get("trajectory_hash") for g in games]
    trajectory_hashes = [h for h in trajectory_hashes if h]
    prefix_hashes = [hashlib.sha256(json.dumps(g.get("search_moves", [])[:12]).encode()).hexdigest() for g in games]
    mate_identical = sum(
        len(o["games"]) == 2 and o["games"][0].get("trajectory_hash") == o["games"][1].get("trajectory_hash")
        for o in openings_breakdown
    )
    mate_identity_rate = mate_identical / len(openings_breakdown) if openings_breakdown else 0.0
    cluster_mid = [tuple(g.get("mid20_key") for g in o["games"]) for o in openings_breakdown]
    unique_cluster_mid = len(set(cluster_mid))
    cluster_ratio = unique_cluster_mid / len(openings_breakdown) if openings_breakdown else 0.0
    seat0_pair = np.asarray([o["games"][0]["candidate_score"] for o in openings_breakdown], dtype=float)
    seat1_pair = np.asarray([o["games"][1]["candidate_score"] for o in openings_breakdown], dtype=float)
    within_pair_correlation = None
    if len(seat0_pair) > 1 and seat0_pair.std() > 0 and seat1_pair.std() > 0:
        within_pair_correlation = float(np.corrcoef(seat0_pair, seat1_pair)[0, 1])
    if cluster_ratio < 0.5 or mate_identity_rate > 0.5:
        diversity_status = "failed"
    elif cluster_ratio < 0.8 or mate_identity_rate > 0.2:
        diversity_status = "suspicious"
    else:
        diversity_status = "healthy"
    cap_healthy = cap_rate <= max_cap_rate
    health_status = "healthy" if cap_healthy and diversity_status == "healthy" else "inconclusive"
    statistically_stronger = lower > 0.5
    practically_stronger = lower > 0.5 + practical_margin
    promoted = health_status == "healthy" and statistically_stronger and practically_stronger
    return {
        "gate_version": EVALUATION_GATE_VERSION,
        "null_hypothesis": "mean paired-opening candidate score <= 0.50",
        "decision_rule": "promote iff healthy and CI lower bound > 0.50 + practical_margin",
        "status": "promote" if promoted else ("inconclusive" if health_status != "healthy" else "do_not_promote"),
        "promoted": promoted,
        "statistically_stronger": statistically_stronger,
        "practically_stronger": practically_stronger,
        "practical_margin": practical_margin,
        "number_of_openings": len(openings_breakdown),
        "number_of_games": len(games),
        "pair_scores": pair_scores,
        "pair_mean_score": float(np.mean(pair_scores)),
        "confidence": confidence,
        "confidence_interval": {"lower": lower, "upper": upper, "method": "paired_percentile_bootstrap",
                                "samples": bootstrap_samples, "seed": bootstrap_seed},
        "capped_games": capped, "cap_rate": cap_rate, "max_cap_rate": max_cap_rate,
        "seat_results": seats,
        "first_seat_score": float(np.mean(first_scores)) if first_scores else 0.0,
        "diversity": {"status": diversity_status, "unique_trajectory_count": len(set(trajectory_hashes)),
                      "unique_search_prefix_count": len(set(prefix_hashes)),
                      "pair_mate_identical_count": mate_identical, "pair_mate_identity_rate": mate_identity_rate,
                      "unique_midgame_cluster_count": unique_cluster_mid,
                      "midgame_cluster_uniqueness_ratio": cluster_ratio,
                      "within_pair_result_correlation": within_pair_correlation},
        "health_status": health_status,
    }


class EvalDistinctnessError(RuntimeError):
    """Raised by evaluate_vs_checkpoint_2p_paired when played-game
    distinctness collapses below MIN_DISTINCTNESS_RATIO - see
    _distinctness_failure_reason for the check itself.

    Carries the full partial result as `.result` - everything that would
    have been returned on success (wins/draws/losses/attempted, the
    distinctness counts, and the real per-opening/per-game breakdown with
    each game's canonical_key), computed from games that were actually
    played before the check ran. A caller (train.py) can still persist this
    via write_eval_breakdown for audit even though no win rate is reported -
    refusing to report a number is only useful if someone can still see WHY,
    and the per-game breakdown is the only place that's visible. `.result`
    does include a "win_rate" key (computed the same way as the healthy
    path) - it's real arithmetic, just not a trustworthy measurement of
    anything, kept for audit ("what would the naive number even have
    shown") the same way this whole investigation started from noticing
    that number looked wrong."""

    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result


def _check_distinctness(mid20_keys: list, final_keys: list, attempted: int) -> tuple:
    """Pure computation, no raising - so it's testable without a GPU/network/
    real games. Returns (distinct_at_mid20, games_reaching_mid20,
    distinct_final). See _distinctness_failure_reason for the actual
    pass/fail check against MIN_DISTINCTNESS_RATIO."""
    games_reaching_mid20 = len(mid20_keys)
    distinct_at_mid20 = len(set(mid20_keys))
    distinct_final = len(set(final_keys))
    return distinct_at_mid20, games_reaching_mid20, distinct_final


def _distinctness_failure_reason(
    distinct_at_mid20: int, games_reaching_mid20: int, distinct_final: int, attempted: int
) -> str | None:
    """None if both distinctness ratios clear MIN_DISTINCTNESS_RATIO, else a
    human-readable reason - self-contained (measured counts, ratio computed
    inline, threshold named) but deliberately does NOT know the iteration
    number or a breakdown file path, since this function has no access to
    either; the caller (evaluate_vs_checkpoint_2p_paired, then train.py)
    adds those, since only train.py actually has that context."""
    if games_reaching_mid20 > 0 and distinct_at_mid20 / games_reaching_mid20 < MIN_DISTINCTNESS_RATIO:
        return (
            f"only {distinct_at_mid20} of {games_reaching_mid20} played games "
            f"({distinct_at_mid20 / games_reaching_mid20:.1%}) are distinct (D4-canonicalised) "
            f"at move {MID_GAME_DISTINCTNESS_CHECKPOINT}, below the {MIN_DISTINCTNESS_RATIO:.0%} floor"
        )
    if attempted > 0 and distinct_final / attempted < MIN_DISTINCTNESS_RATIO:
        return (
            f"only {distinct_final} of {attempted} played games "
            f"({distinct_final / attempted:.1%}) are distinct (D4-canonicalised) at their final "
            f"position, below the {MIN_DISTINCTNESS_RATIO:.0%} floor"
        )
    return None


def _random_move(env: ColourWarsEnv) -> int:
    legal = env.legal_moves()
    return int(random.choice(legal))


def _mcts_move(env: ColourWarsEnv, net: ColourWarsNet, device, num_simulations: int) -> int:
    root = run_mcts(env, net, device, num_simulations=num_simulations, add_root_noise=False)
    pi = visit_count_policy(root, env.rows * env.cols, temperature=0.0)
    return int(np.argmax(pi))


def _play_game(candidate_net, opponent_net_or_none, device, num_players, num_simulations,
               max_moves=HARD_MOVE_CAP_DEFAULT):
    env = ColourWarsEnv(num_players)
    candidate_seat = random.randrange(num_players)

    move_count = 0
    while not env.done and move_count < max_moves:
        if env.current_player == candidate_seat:
            action = _mcts_move(env, candidate_net, device, num_simulations)
        elif opponent_net_or_none is None:
            action = _random_move(env)
        else:
            action = _mcts_move(env, opponent_net_or_none, device, num_simulations)
        env = env.step(action)
        move_count += 1

    return env.winner == candidate_seat if env.done else False


def evaluate_vs_random(net: ColourWarsNet, device, num_games: int = 20, num_simulations: int = 50,
                       max_moves: int = HARD_MOVE_CAP_DEFAULT) -> float:
    wins = 0
    for _ in range(num_games):
        n_players = random.choice([2, 3, 4])
        if _play_game(net, None, device, n_players, num_simulations, max_moves=max_moves):
            wins += 1
    return wins / num_games


def evaluate_vs_checkpoint(
    net: ColourWarsNet, checkpoint_path: str, device, num_games: int = 20, num_simulations: int = 50,
    max_moves: int = HARD_MOVE_CAP_DEFAULT,
) -> float:
    """Mixed 2/3/4-player win rate vs a checkpoint. Diagnostic only - NOT used
    for promotion (see evaluate_vs_checkpoint_2p_paired). At exact parity a
    free-for-all's expected win rate is 1/num_players, not 50%, so a single
    blended number here is meaningless as a gating threshold; it's kept only
    as a logged sanity-check metric."""
    opponent = ColourWarsNet().to(device)
    opponent.load_state_dict(_load_model_state(checkpoint_path, device))
    opponent.eval()

    wins = 0
    for _ in range(num_games):
        n_players = random.choice([2, 3, 4])
        if _play_game(net, opponent, device, n_players, num_simulations, max_moves=max_moves):
            wins += 1
    return wins / num_games


def _generate_random_opening(opening_plies: int) -> tuple:
    """Plays `opening_plies` moves of a fresh 2-player game using uniform-
    random legal moves - no network, no MCTS, no policy at all. Replaces
    the old MCTS-sampled-at-temperature approach: even at
    opening_temperature=0.5, a strong reference network's own policy was
    peaked enough that 100 nominally different openings collapsed to a
    handful of positions by move 20 (see the 2026-08-31 eval-harness
    investigation - 12 distinct out of 100, one group covering 54; the
    formula `visit_counts ** (1/T)` SHARPENS for T<1, so 0.5 was making
    this worse, not better). Uniform-random can't collapse the same way -
    there's no policy to be peaked - and this was validated directly before
    building it: 89 distinct out of 90 at move 20 for random openings
    continued the same way, vs. 12 out of 100 for the old sampler.

    Returns (actions, canonical_key) - the action list so the exact same
    opening can be replayed deterministically (via env.step, no re-search)
    for a seat-swapped pairing, and its D4-canonicalised position so the
    caller can dedupe without re-deriving it."""
    env = ColourWarsEnv(2)
    actions = []
    for _ in range(opening_plies):
        if env.done:
            break
        legal = env.legal_moves()
        action = int(random.choice(legal))
        env = env.step(action)
        actions.append(action)
    return actions, canonical_key(env.state.board)


def _generate_distinct_random_openings(num_openings: int, opening_plies: int) -> list:
    """Generates `num_openings` openings, deduped under D4 canonical
    position (board_symmetry.canonical_key) - "100 openings" should mean
    100 genuinely distinct starting positions, not 100 labels that might
    collapse onto a handful under symmetry. Retries a fresh random opening
    on a collision; RAISES if it can't find enough within a generous
    budget rather than silently returning fewer than asked for - on a
    49-cell board this should be astronomically unlikely for any
    reasonable opening_plies/num_openings, so hitting the budget means
    something is actually wrong (opening_plies too small for the requested
    count, or the random source isn't behaving), not routine variance.

    Returns a list of {"opening_actions": [...], "canonical_key": ...}."""
    seen_keys = set()
    result = []
    attempts = 0
    max_attempts = num_openings * MAX_OPENING_ATTEMPTS_PER_OPENING
    while len(result) < num_openings:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not generate {num_openings} distinct (D4-canonicalised) random "
                f"openings after {attempts - 1} attempts - only found {len(result)}. This "
                f"should be astronomically unlikely for uniform-random openings; something "
                f"is almost certainly wrong (opening_plies too small for the requested "
                f"count, or the random source isn't actually random)."
            )
        actions, key = _generate_random_opening(opening_plies)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        result.append({"opening_actions": actions, "canonical_key": key})
    return result


def _play_paired_2p_games(candidate_net: ColourWarsNet, opponent_net: ColourWarsNet, device,
                           num_simulations: int, opening_actions: list,
                           max_moves: int = HARD_MOVE_CAP_DEFAULT) -> list:
    """Replays one pre-generated opening twice from the identical position -
    once with the candidate seated first, once seated second - then finishes
    each game greedily (temperature 0, no root noise, matching KataGo's
    gating protocol). Seat/first-player advantage, which the 3-dot opening
    rule amplifies, cancels out exactly this way instead of adding variance.

    A game hitting max_moves without a winner is scored as a DRAW (0.5 to
    each side), not dropped - engine-tournament adjudication convention.
    Discarding it instead would let the eval's effective sample size (and
    thus its denominator) silently shrink by however many games happened to
    grind out, which is exactly the mechanism that made an earlier run's
    win_rate_vs_best swing between a 26%- and 51%-game dropout rate across
    otherwise-similar matches. Returns one dict per attempted game (always
    length 2, one per seat assignment) - each also carries mid20_key (the
    D4-canonicalised board at the first move reaching
    MID_GAME_DISTINCTNESS_CHECKPOINT, or None if the game ended before
    then) and final_key (canonicalised board at whatever move the game
    actually ended, decided or capped) - see
    evaluate_vs_checkpoint_2p_paired's distinctness invariant, which is
    what these two exist for: generation-time dedup only guarantees the
    OPENINGS were distinct, not that they're still distinct once played
    out."""
    games = []
    for candidate_seat in (0, 1):
        env = ColourWarsEnv(2)
        for a in opening_actions:
            env = env.step(a)
        move_count = len(opening_actions)
        search_moves = []
        mid20_key = canonical_key(env.state.board) if move_count >= MID_GAME_DISTINCTNESS_CHECKPOINT else None
        while not env.done and move_count < max_moves:
            net = candidate_net if env.current_player == candidate_seat else opponent_net
            action = _mcts_move(env, net, device, num_simulations)
            env = env.step(action)
            search_moves.append(action)
            move_count += 1
            if mid20_key is None and move_count >= MID_GAME_DISTINCTNESS_CHECKPOINT:
                mid20_key = canonical_key(env.state.board)
        if env.done:
            candidate_score = 1.0 if env.winner == candidate_seat else 0.0
            reason = "decided"
        else:
            candidate_score = 0.5
            reason = "max_moves_reached (scored as draw)"
        games.append({
            "candidate_seat": candidate_seat,
            "decided": env.done,
            "candidate_score": candidate_score,
            "move_count": move_count,
            "reason": reason,
            "mid20_key": mid20_key,
            "final_key": canonical_key(env.state.board),
            "search_moves": search_moves,
            "trajectory_hash": _trajectory_hash(opening_actions, search_moves),
        })
    return games


def board_from_flat(owners: list, counts: list, rows: int, cols: int) -> list:
    """Inverse of the Rust engine's flat_owners/flat_counts (game::flat_owners/
    flat_counts, rust/src/game.rs) - the only glue needed to keep
    board_symmetry.canonical_key as the single source of truth for D4
    canonicalisation instead of porting it into Rust too (see
    paired_eval.rs's module docs for why: two implementations could
    silently drift apart on what counts as "the same position"). -1 means
    empty, matching the Rust side's own convention."""
    return [
        [
            Cell(owner=(None if owners[r * cols + c] == -1 else owners[r * cols + c]),
                 count=counts[r * cols + c])
            for c in range(cols)
        ]
        for r in range(rows)
    ]


def _play_paired_2p_games_batch_rust(candidate_net: ColourWarsNet, opponent_net: ColourWarsNet, device,
                                      num_simulations: int, openings: list, max_moves: int,
                                      batch_size: int, opponent_num_simulations: int | None = None) -> list:
    """Bulk Rust-backed equivalent of calling _play_paired_2p_games once per
    opening - one call to colourwars_rs.run_batched_paired_eval_rust covers
    every opening's both seat assignments at once, batching MCTS leaf
    evaluations across all of them for throughput (see paired_eval.rs).
    Returns a list of length len(openings), each entry the same
    [seat0_game_dict, seat1_game_dict] shape _play_paired_2p_games produces
    - candidate_seat/decided/candidate_score/move_count/reason/mid20_key/
    final_key - so evaluate_vs_checkpoint_2p_paired's aggregation loop
    doesn't need to know which backend produced them."""
    import colourwars_rs as rs

    from colourwars.rust_selfplay import _make_numpy_forward_fn

    candidate_fn = _make_numpy_forward_fn(candidate_net, device)
    opponent_fn = _make_numpy_forward_fn(opponent_net, device)

    records = rs.run_batched_paired_eval_rust(
        candidate_fn, opponent_fn,
        [o["opening_actions"] for o in openings],
        num_simulations=num_simulations, batch_size=batch_size,
        # Only passed when set, so the symmetric call is byte-for-byte the one
        # every existing evaluation made.
        **({} if opponent_num_simulations is None else {"opponent_num_simulations": opponent_num_simulations}),
        mid_checkpoint_ply=MID_GAME_DISTINCTNESS_CHECKPOINT, max_moves=max_moves,
    )

    # Indexed by candidate_seat explicitly, NOT by arrival order: the two
    # seat-games for one opening are separate games that can finish (and so
    # appear in `records`) in EITHER order depending on which one happens to
    # complete first in the real concurrent slot-pool execution (see
    # paired_eval.rs) - a naive .append() would silently produce
    # [seat1, seat0] whenever seat 1 finished first, breaking the
    # [seat0_game_dict, seat1_game_dict] contract this function promises.
    # Found via the 2026-08-31 compare_rust_eval.py parity investigation:
    # its own zip(python_games, rust_games) comparison assumed positional
    # correspondence, so this exact bug made same-opening/different-seat
    # games look like divergent play when they were never paired at all.
    per_opening: list = [[None, None] for _ in openings]
    for rec in records:
        mid_key = (
            canonical_key(board_from_flat(rec.mid_owners, rec.mid_counts, ROWS, COLS))
            if rec.mid_owners is not None else None
        )
        final_key = canonical_key(board_from_flat(rec.final_owners, rec.final_counts, ROWS, COLS))
        per_opening[rec.opening_index][rec.candidate_seat] = {
            "candidate_seat": rec.candidate_seat,
            "decided": rec.decided,
            "candidate_score": rec.candidate_score,
            "move_count": rec.move_count,
            "reason": "decided" if rec.decided else "max_moves_reached (scored as draw)",
            "mid20_key": mid_key,
            "final_key": final_key,
            "search_moves": list(getattr(rec, "search_moves", [])),
            "trajectory_hash": _trajectory_hash(openings[rec.opening_index]["opening_actions"], getattr(rec, "search_moves", [])),
        }
    return per_opening


def evaluate_vs_checkpoint_2p_paired(
    net: ColourWarsNet, checkpoint_path: str, device,
    num_openings: int = 100, num_simulations: int = 50,
    opening_plies: int = 8, opening_temperature: float = 0.5,
    max_moves: int = HARD_MOVE_CAP_DEFAULT,
    eval_backend: str = "python", eval_batch_size: int = 64, openings: list | None = None,
    bootstrap_seed: int = 0, bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    confidence: float = 0.95, max_cap_rate: float = DEFAULT_MAX_CAP_RATE,
    practical_margin: float = 0.0, candidate_identity: dict | None = None,
    opponent_identity: dict | None = None, raise_on_legacy_distinctness: bool = True,
    opponent_num_simulations: int | None = None,
) -> dict:
    """The promotion-gating metric: 2-player only (a 55% bar is only
    meaningful in a symmetric two-player match - a 3/4-player free-for-all's
    parity win rate is 1/num_players, not 50%), with `num_openings` distinct
    openings each played twice (candidate both seats) so first-player
    advantage cancels instead of adding noise. A game that hits max_moves is
    scored as a 0.5/0.5 draw rather than discarded (see _play_paired_2p_games).

    Openings are uniform-random legal moves, deduped under D4 symmetry, not
    MCTS-sampled from a reference network (see _generate_distinct_random_
    openings) - `opening_temperature` is accepted but no longer used; kept
    in the signature so existing callers (train.py) don't need updating
    just for this change.

    Distinctness invariant: generation-time dedup (see
    _generate_distinct_random_openings) only guarantees the OPENINGS were
    distinct - it says nothing about whether the PLAYED games are still
    distinct once both sides finish greedily, which is exactly what the
    old MCTS-sampled harness got wrong (openings looked fine; by move 20
    they'd collapsed to a handful of repeated scenarios anyway). So this
    checks the actual played games, at MID_GAME_DISTINCTNESS_CHECKPOINT
    (move 20) and at each game's own final position, and RAISES rather
    than returning a win rate if either falls below MIN_DISTINCTNESS_RATIO
    - a collapsed sample must produce no win rate at all, not a number
    that looks like it came from `attempted` independent trials when it
    didn't.

    Returns a dict, not a bare float:
      win_rate: total candidate_score / attempted - attempted is always
        2 * num_openings now, since nothing is ever discarded from the
        denominator.
      wins, draws, losses (by candidate_score: 1.0/0.5/0.0), attempted
      distinct_opening_count: how many of the num_openings requested were
        actually generated (always == num_openings; the generator raises
        rather than returning fewer - kept here so it's visible without
        cross-referencing the call).
      distinct_at_mid20 / games_reaching_mid20: distinctness of PLAYED
        games at move 20, among games that got that far.
      distinct_final / attempted: distinctness of every played game's own
        final position (decided or capped).
      openings: full per-opening breakdown (opening plies + both games'
        candidate_seat/decided/candidate_score/move_count/reason/
        mid20_key/final_key) for diagnosing exactly which positions/seats
        produced the result.

    eval_backend: "python" (default) uses the original pure-Python
      single-game MCTS path (_mcts_move/_play_paired_2p_games) - the
      trusted, production path this session's investigation has been
      built and verified against. "rust" uses
      colourwars_rs.run_batched_paired_eval_rust (see paired_eval.rs) -
      much faster (the same Rust engine+MCTS self-play already uses,
      never before applied to eval), but requires explicit opt-in: eval
      directly gates promotion, so this must not become the default
      without reviewing compare_rust_eval.py's verification results
      first (see AGREED_NOT_IMPLEMENTED.md). eval_batch_size only matters
      for the rust backend - concurrent games per MCTS round.
    """
    del opening_temperature  # unused - see docstring
    # opponent_num_simulations (rust backend only): the opponent searches with
    # its own budget, for search-budget diagnostics. None means both sides
    # use num_simulations, as every promotion evaluation does. 0 means the
    # side plays its raw policy argmax (see paired_eval.rs).
    if opponent_num_simulations is not None and eval_backend != "rust":
        raise ValueError("opponent_num_simulations needs eval_backend='rust'")

    opponent = ColourWarsNet().to(device)
    opponent.load_state_dict(_load_model_state(checkpoint_path, device))
    opponent.eval()

    openings = openings if openings is not None else _generate_distinct_random_openings(num_openings, opening_plies)
    if len(openings) != num_openings:
        raise ValueError(f"opening manifest has {len(openings)} openings, expected {num_openings}")

    if eval_backend == "rust":
        per_opening_games = _play_paired_2p_games_batch_rust(
            net, opponent, device, num_simulations, openings, max_moves, eval_batch_size,
            opponent_num_simulations=opponent_num_simulations,
        )
    elif eval_backend == "python":
        per_opening_games = None  # computed inline per-opening below, as before this flag existed
    else:
        raise ValueError(f"eval_backend must be 'python' or 'rust', got {eval_backend!r}")

    total_score = 0.0
    wins = 0
    draws = 0
    losses = 0
    attempted = 0
    mid20_keys = []
    final_keys = []
    openings_breakdown = []
    for opening_idx, opening in enumerate(openings):
        opening_actions = opening["opening_actions"]
        if eval_backend == "rust":
            games = per_opening_games[opening_idx]
        else:
            games = _play_paired_2p_games(net, opponent, device, num_simulations, opening_actions, max_moves=max_moves)
        for g in games:
            attempted += 1
            total_score += g["candidate_score"]
            if g["candidate_score"] == 1.0:
                wins += 1
            elif g["candidate_score"] == 0.5:
                draws += 1
            else:
                losses += 1
            if g["mid20_key"] is not None:
                mid20_keys.append(g["mid20_key"])
            final_keys.append(g["final_key"])
        openings_breakdown.append({
            "opening_index": opening_idx,
            "opening_actions": opening_actions,
            "canonical_key": opening["canonical_key"],
            "games": games,
        })

    distinct_at_mid20, games_reaching_mid20, distinct_final = _check_distinctness(
        mid20_keys, final_keys, attempted
    )

    result = {
        "win_rate": (total_score / attempted) if attempted else 0.0,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "attempted": attempted,
        "distinct_opening_count": len(openings),
        "distinct_at_mid20": distinct_at_mid20,
        "games_reaching_mid20": games_reaching_mid20,
        "distinct_final": distinct_final,
        "openings": openings_breakdown,
        "candidate_identity": candidate_identity,
        "opponent_identity": opponent_identity,
        "evaluation_semantics": EVALUATION_SEMANTICS_VERSION,
        "game_termination_semantics": GAME_TERMINATION_SEMANTICS,
        "evaluation_config": {"num_openings": num_openings, "num_simulations": num_simulations,
                              "opponent_num_simulations": opponent_num_simulations,
                              "opening_plies": opening_plies, "max_moves": max_moves,
                              "evaluation_semantics": EVALUATION_SEMANTICS_VERSION,
                              "game_termination_semantics": GAME_TERMINATION_SEMANTICS,
                              "eval_backend": eval_backend, "eval_batch_size": eval_batch_size},
    }
    result["gate"] = analyse_paired_results(
        openings_breakdown, confidence=confidence, bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed, max_cap_rate=max_cap_rate, practical_margin=practical_margin,
    )

    # Conservative on purpose - a healthy run (validated 2026-08-31 with
    # real uniform-random openings) held 89/90 (99%) distinct at move 20;
    # the broken MCTS-sampled run this replaces held 12/100 (12%). 50%
    # leaves an enormous margin on both sides while still catching a real
    # collapse immediately, rather than needing to be tuned precisely.
    #
    # `result` is built BEFORE this check (not after, as originally written)
    # specifically so a failure can still carry it - see EvalDistinctnessError.
    # A caller that only has a bare RuntimeError with a message has no way to
    # see which openings collapsed; a caller with .result can still persist
    # and audit the full breakdown even though no win rate is trustworthy.
    failure_reason = _distinctness_failure_reason(
        distinct_at_mid20, games_reaching_mid20, distinct_final, attempted
    )
    if failure_reason is not None and raise_on_legacy_distinctness:
        raise EvalDistinctnessError(
            f"Eval sample has collapsed - {failure_reason}. Refusing to report a win rate "
            f"built on a collapsed sample.",
            result=result,
        )
    if failure_reason is not None:
        result["gate"]["diversity"]["legacy_d4_failure_reason"] = failure_reason
        result["gate"]["diversity"]["status"] = "failed"
        result["gate"]["health_status"] = "inconclusive"
        result["gate"]["status"] = "inconclusive"
        result["gate"]["promoted"] = False

    return result
