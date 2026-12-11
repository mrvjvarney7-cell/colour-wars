"""Strict deterministic Python/Rust evaluator semantics check for CI/debugging."""
from __future__ import annotations

import argparse
import json
import numpy as np
import torch

import colourwars_rs as rs

from colourwars.env import MAX_PLAYERS, ColourWarsEnv
from colourwars.game import COLS, ROWS
from colourwars.mcts import run_mcts


class FixedOutputNet:
    """Backend-independent exact outputs: zero logits and zero values."""
    def predict(self, state_tensor, device):
        return np.zeros(ROWS * COLS, np.float32), np.zeros(MAX_PLAYERS, np.float32)


def fixed_forward(states):
    n = len(states)
    return np.zeros((n, ROWS * COLS), np.float32), np.zeros((n, MAX_PLAYERS), np.float32)


def strict_trace_parity(opening_actions=(), num_simulations=16, max_moves=80, c_puct=1.5):
    """Fail on the first legal/search/action/state/adjudication divergence."""
    device = torch.device("cpu")
    py_env = ColourWarsEnv(2)
    rs_state = rs.create_game(2, ROWS, COLS)
    history = []
    for action in opening_actions:
        if action not in py_env.legal_moves():
            raise AssertionError(f"illegal opening action {action}")
        py_env = py_env.step(action)
        rs_state, _ = rs.play_move(rs_state, action // COLS, action % COLS)
        history.append(action)

    trace = []
    while not py_env.done and len(history) < max_moves:
        py_legal = py_env.legal_moves()
        rs_legal = sorted(r * COLS + c for r, c in rs_state.legal_moves())
        if py_legal != rs_legal:
            raise AssertionError(f"legal moves diverged at ply {len(history)}")
        root = run_mcts(py_env, FixedOutputNet(), device, num_simulations=num_simulations,
                        c_puct=c_puct, add_root_noise=False)
        py_counts = [root.children[a].visit_count if a in root.children else 0 for a in range(ROWS * COLS)]
        rs_counts = list(rs.debug_root_visit_counts_rust(
            fixed_forward, [history], num_simulations=num_simulations, c_puct=c_puct,
        )[0])
        if py_counts != rs_counts:
            raise AssertionError(f"root visits diverged at ply {len(history)}: {py_counts} != {rs_counts}")
        action = int(np.argmax(py_counts))
        if action != int(np.argmax(rs_counts)):
            raise AssertionError(f"selected action diverged at ply {len(history)}")
        py_env = py_env.step(action)
        rs_state, _ = rs.play_move(rs_state, action // COLS, action % COLS)
        py_owners = [-1 if c.owner is None else c.owner for row in py_env.state.board for c in row]
        py_counts_board = [c.count for row in py_env.state.board for c in row]
        if py_owners != rs_state.board_owners() or py_counts_board != rs_state.board_counts():
            raise AssertionError(f"resulting state diverged after ply {len(history)}")
        trace.append({"ply": len(history), "legal_moves": py_legal, "root_visit_counts": py_counts, "action": action})
        history.append(action)

    rs_winner = rs_state.winner if rs_state.winner is not None else None
    if py_env.done != rs_state.game_over or py_env.winner != rs_winner:
        raise AssertionError("terminal adjudication diverged")
    capped = not py_env.done and len(history) >= max_moves
    score = .5 if capped else (1.0 if py_env.winner == 0 else 0.0)
    return {"trace": trace, "decided": py_env.done, "capped": capped,
            "candidate_seat": 0, "candidate_score": score, "moves": history}


def main():
    parser=argparse.ArgumentParser(description="Fail-fast deterministic Python/Rust evaluator trace parity")
    parser.add_argument("--opening-actions", default="", help="comma-separated flat action indices")
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--max-moves", type=int, default=80)
    args=parser.parse_args()
    opening=[int(x) for x in args.opening_actions.split(",") if x.strip()]
    result=strict_trace_parity(opening,args.simulations,args.max_moves)
    print(json.dumps({k:v for k,v in result.items() if k!="trace"},indent=2))
    print(f"strict parity passed for {len(result['trace'])} searched plies")


if __name__ == "__main__":
    main()
