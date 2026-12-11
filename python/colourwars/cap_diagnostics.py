"""Opt-in, immutable move-cap diagnostics (never used by promotion)."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from colourwars.board_symmetry import canonical_key
from colourwars.env import ColourWarsEnv
from colourwars.evaluate import _load_model_state, _play_paired_2p_games_batch_rust
from colourwars.experiment import atomic_json_write, model_content_hash
from colourwars.game import play_move
from colourwars.network import ColourWarsNet
from colourwars.rust_selfplay import _make_numpy_forward_fn


SCHEMA_VERSION = "cap-diagnostic-v1"


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _state_key(state) -> list:
    # Everything that affects legal futures. total_moves is represented by the
    # per-player opening flags; including the ever-growing counter would make
    # genuine rules-state repetitions impossible to observe.
    return [
        [[[c.owner if c.owner is not None else -1, c.count] for c in row] for row in state.board],
        state.current_player_index,
        [[p.id, p.active, p.has_moved] for p in state.players],
        state.game_over,
        state.winner,
    ]


def _board_summary(state) -> dict:
    owners = Counter(c.owner for row in state.board for c in row if c.owner is not None)
    return {"occupied_cells": sum(owners.values()), "total_orbs": sum(c.count for row in state.board for c in row),
            "owned_cells": {str(k): v for k, v in sorted(owners.items())}}


def replay_trace(opening_actions: list[int], search_moves: list[int]) -> dict:
    env = ColourWarsEnv(2)
    records, hashes, d4_hashes = [], [], []
    actions = list(opening_actions) + list(search_moves)
    for ply, action in enumerate(actions, 1):
        before = env.state
        legal = env.legal_moves()
        if action not in legal:
            raise AssertionError(f"illegal recorded action {action} at ply {ply}")
        result = play_move(before, *divmod(action, env.cols))
        after = result.state
        changed_owner = sum(a.owner != b.owner for ar, br in zip(before.board, after.board) for a, b in zip(ar, br))
        state_hash = _sha(_state_key(after))
        d4_hash = _sha(canonical_key(after.board))
        hashes.append(state_hash); d4_hashes.append(d4_hash)
        records.append({
            "ply": ply, "player": before.current_player_index, "action": action,
            "legal_move_count": len(legal), "state_hash": state_hash,
            "d4_canonical_state_hash": d4_hash,
            "active_players": [p.id for p in after.players if p.active],
            "eliminated_players": [p.id for p in after.players if not p.active],
            "summary": _board_summary(after), "owner_changes": changed_owner,
            "cascade_waves": len(result.steps),
            "unstable_cells_after": sum(c.count >= 4 for row in after.board for c in row),
        })
        env = ColourWarsEnv.from_state(after)

    positions = defaultdict(list)
    for i, h in enumerate(hashes, 1): positions[h].append(i)
    repeats = [(h, xs) for h, xs in positions.items() if len(xs) > 1]
    gaps = [b-a for _, xs in repeats for a, b in zip(xs, xs[1:])]
    windows = {}
    for n in (20, 50, 100):
        tail = hashes[-n:]
        windows[str(n)] = {"plies": len(tail), "unique_states": len(set(tail)),
                           "unique_d4_states": len(set(d4_hashes[-n:]))}
    tail50 = records[-50:]
    owner_change_rate = sum(r["owner_changes"] > 0 for r in tail50) / len(tail50) if tail50 else 0
    short_cycle = bool(gaps and Counter(gaps).most_common(1)[0][0] <= 12 and Counter(gaps).most_common(1)[0][1] >= 2)
    if short_cycle:
        category = "exact_short_cycle"
    elif len(set(hashes[-50:])) <= 15:
        category = "low_state_diversity_oscillation"
    elif owner_change_rate <= .10:
        category = "no_progress"
    else:
        category = "materially_evolving"
    opening_env = ColourWarsEnv(2)
    for action in opening_actions: opening_env = opening_env.step(action)
    opening_state = _state_key(opening_env.state)
    return {
        "opening_state": opening_state, "full_action_sequence": actions,
        "moves": records, "final_state": _state_key(env.state),
        "analysis": {"category": category, "first_repetition_ply": min((xs[1] for _, xs in repeats), default=None),
                     "exact_repeated_state_count": len(repeats), "cycle_gap_counts": dict(Counter(gaps)),
                     "tail_owner_change_rate": owner_change_rate, "tail_windows": windows},
    }


def load_openings(path: Path, limit: int | None = None) -> list[dict]:
    data = json.loads(path.read_text())
    values = data["openings"] if isinstance(data, dict) else data
    out = [{"opening_id": str(o.get("opening_id", o.get("opening_index", i))),
            "opening_actions": list(o["opening_actions"]), "canonical_key": o.get("canonical_key")}
           for i, o in enumerate(values)]
    return out[:limit] if limit else out


def _identity(path: Path, state: dict) -> dict:
    raw = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"model_id": f"legacy:{path.name}:{raw[:12]}", "model_content_hash": model_content_hash(state),
            "artifact_sha256": raw, "path": str(path.resolve()), "lineage": "legacy_unknown"}


def run_diagnostic(candidate_path: Path, opponent_path: Path, openings: list[dict], *, simulations=100,
                   max_moves=300, batch_size=32, root_details=False, agent_mode="mcts", seed=0) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cs = _load_model_state(candidate_path, device); os_ = _load_model_state(opponent_path, device)
    candidate = ColourWarsNet().to(device); candidate.load_state_dict(cs); candidate.eval()
    opponent = ColourWarsNet().to(device); opponent.load_state_dict(os_); opponent.eval()
    candidate_identity = _identity(candidate_path, cs); opponent_identity = _identity(opponent_path, os_)
    evaluation_id = f"diagnostic-{uuid.uuid4()}"
    if agent_mode == "mcts":
        games = _play_paired_2p_games_batch_rust(candidate, opponent, device, simulations, openings, max_moves, batch_size)
    else:
        rng = np.random.default_rng(seed)
        games = []
        for opening in openings:
            pair = []
            for seat in (0, 1):
                env = ColourWarsEnv(2)
                for action in opening["opening_actions"]: env = env.step(action)
                search_moves = []
                while not env.done and len(opening["opening_actions"]) + len(search_moves) < max_moves:
                    legal = env.legal_moves()
                    if agent_mode == "random": action = int(rng.choice(legal))
                    else:
                        net = candidate if env.current_player == seat else opponent
                        logits, _ = net.predict(torch.from_numpy(env.encode_state()), device)
                        action = int(max(legal, key=lambda a: (float(logits[a]), -a)))
                    search_moves.append(action); env = env.step(action)
                score = .5 if not env.done else (1.0 if env.winner == seat else 0.0)
                pair.append({"candidate_seat": seat, "decided": env.done, "candidate_score": score,
                             "move_count": len(opening["opening_actions"])+len(search_moves),
                             "reason": "decided" if env.done else "max_moves_reached (scored as draw)",
                             "mid20_key": None, "final_key": canonical_key(env.state.board),
                             "search_moves": search_moves})
            games.append(pair)
    rows = []
    for oi, pair in enumerate(games):
        for game in pair:
            trace = replay_trace(openings[oi]["opening_actions"], game["search_moves"])
            rows.append({"evaluation_id": evaluation_id, "opening_id": openings[oi]["opening_id"],
                         "candidate_model_id": candidate_identity["model_id"],
                         "candidate_model_hash": candidate_identity["model_content_hash"],
                         "opponent_model_id": opponent_identity["model_id"],
                         "opponent_model_hash": opponent_identity["model_content_hash"], **game, **trace})
    if root_details:
        import colourwars_rs as rs
        groups = {"candidate": [], "opponent": []}
        all_actions = {o["opening_id"]: o["opening_actions"] for o in openings}
        for gi, game in enumerate(rows):
            history = list(all_actions[game["opening_id"]])
            opening_len = len(history)
            for mi, move in enumerate(game["moves"]):
                if mi < opening_len:
                    continue
                role = "candidate" if move["player"] == game["candidate_seat"] else "opponent"
                groups[role].append((gi, mi, list(history)))
                history.append(move["action"])
        for role, entries in groups.items():
            if not entries: continue
            net = candidate if role == "candidate" else opponent
            fn = _make_numpy_forward_fn(net, device)
            histories = [e[2] for e in entries]
            counts = rs.debug_root_visit_counts_rust(fn, histories, num_simulations=simulations, c_puct=1.5)
            states, legal_sets = [], []
            for history in histories:
                env = ColourWarsEnv(2)
                for action in history: env = env.step(action)
                states.append(env.encode_state())
                legal_sets.append(env.legal_moves())
            logits, values = fn(np.asarray(states, dtype=np.float32))
            for (gi, mi, _), visits, policy, value, legal in zip(entries, counts, logits, values, legal_sets):
                top = sorted(range(len(visits)), key=lambda a: (-visits[a], a))[:5]
                chosen = rows[gi]["moves"][mi]["action"]
                raw_best = max(legal, key=lambda a: policy[a])
                rows[gi]["moves"][mi]["search"] = {
                    "chosen_action_visits": int(visits[chosen]),
                    "top_actions": [{"action": a, "visits": int(visits[a])} for a in top if visits[a]],
                    "raw_network_preferred_action": int(raw_best),
                    "raw_network_chosen_logit": float(policy[chosen]),
                    "raw_network_value_for_mover": float(value[0]),
                }
    lengths = [g["move_count"] for g in rows]
    capped = [g for g in rows if not g["decided"]]
    categories = Counter(g["analysis"]["category"] for g in capped)
    return {
        "schema_version": SCHEMA_VERSION, "diagnostic_only": True, "excluded_from_promotion_history": True,
        "diagnostic_id": evaluation_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "candidate": candidate_identity, "opponent": opponent_identity,
        "configuration": {"backend": "rust" if agent_mode == "mcts" else "python", "agent_mode": agent_mode,
                          "num_simulations": simulations if agent_mode == "mcts" else 0, "max_moves": max_moves,
                          "batch_size": batch_size, "root_noise": False, "temperature": 0,
                          "root_details": root_details, "seed": seed},
        "opening_manifest_hash": _sha([[o["opening_id"], o["opening_actions"]] for o in openings]),
        "openings": openings, "games": rows,
        "aggregate": {"games": len(rows), "capped": len(capped), "cap_rate": len(capped)/len(rows),
                      "decisive": len(rows)-len(capped), "mean_length": statistics.mean(lengths),
                      "median_length": statistics.median(lengths), "capped_categories": dict(categories)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True); p.add_argument("--opponent", type=Path, required=True)
    p.add_argument("--openings", type=Path, required=True); p.add_argument("--opening-limit", type=int)
    p.add_argument("--simulations", type=int, default=100); p.add_argument("--max-moves", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root-details", action="store_true")
    p.add_argument("--agent-mode", choices=("mcts", "policy", "random"), default="mcts")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.out.exists(): raise FileExistsError(f"immutable diagnostic already exists: {a.out}")
    result = run_diagnostic(a.candidate, a.opponent, load_openings(a.openings, a.opening_limit),
                            simulations=a.simulations, max_moves=a.max_moves, batch_size=a.batch_size,
                            root_details=a.root_details, agent_mode=a.agent_mode, seed=a.seed)
    atomic_json_write(a.out, result)
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__": main()
