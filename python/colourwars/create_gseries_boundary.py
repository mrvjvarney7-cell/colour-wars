"""Create the immutable I52 -> G-series configuration correction boundary."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from colourwars.experiment import ExperimentStore
from colourwars.gseries import G_SERIES_NAME, G_SERIES_SCHEMA_VERSION, write_immutable_branch_config
from colourwars.regime import EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS, TRAINING_REGIME_VERSION


def _git_revision(repo: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def create(root: Path, run_id: str, repo: Path) -> tuple[Path, str]:
    store = ExperimentStore(root)
    state = store.load_run_state(run_id)
    if state is None or state.get("active_attempt") is not None or state.get("next_attempt_id") != 1:
        raise RuntimeError("G-series boundary requires an idle, never-started attempt-1 run")
    learner = store.load_checkpoint("learner_latest")
    if learner["model_id"] != "legacy-iter52-cap300" or learner["learner_generation"] != 0:
        raise RuntimeError("G-series root is not the verified I52 import")
    path = (store.runs / run_id / "branch-config.json").resolve()
    previous = {
        "games_per_generation": learner["selfplay_config"]["games_per_iter"],
        "replay_buffer_games": learner["training_config"]["replay_buffer_games"],
        "selfplay_batch_size": learner["selfplay_config"]["selfplay_batch_size"],
    }
    config = {
        "schema_version": G_SERIES_SCHEMA_VERSION,
        "event": "g_series_configuration_boundary",
        "run_id": run_id,
        "created_at": time.time(),
        "code_revision": _git_revision(repo),
        "reason": "boundary initializer recorded generic defaults instead of historical full-run configuration",
        "parent": {"generation_label": "I52", "model_id": learner["model_id"],
                   "model_content_hash": learner["model_content_hash"],
                   "checkpoint_content_hash": learner["checkpoint_content_hash"]},
        "previous_imported_defaults": previous,
        "authoritative_config": {
            "games_per_generation": 1500, "replay_buffer_games": 12000,
            "selfplay_batch_size": 64, "mcts_simulations": 100, "selfplay_backend": "rust",
            "symmetry_augmentation": True, "epochs": 4, "batch_size": 64,
            "base_learning_rate": 0.001, "lr_decay_gamma": 0.7,
            "lr_decay_every": 10, "lr_decay_origin": 41,
            "selfplay_max_moves": 1200, "evaluation_max_moves": 1200,
            "training_regime": TRAINING_REGIME_VERSION,
            "game_termination_semantics": GAME_TERMINATION_SEMANTICS,
            "evaluation_semantics": EVALUATION_SEMANTICS_VERSION,
            "evaluation_gate": "paired-bootstrap-v1",
        },
        "naming": {"series": G_SERIES_NAME, "next_generation_number": 1,
                   "next_generation_label": "G1", "parent_generation_label": "I52"},
        "schedule": {"next_schedule_iteration": 53,
                     "note": "human G numbering is independent of historical LR progression"},
        "replay_root": {"current_games": 0, "capacity_games": 12000,
                        "initialization": "empty; populate with normal I52 self-play; no implicit prefill",
                        "historical_replay_available": False},
        "evidence": {
            "games_per_generation": "checkpoints/training_log.jsonl iterations 1-51: games=1500",
            "replay_buffer_games": "checkpoints/train_run.log: Replay buffer: 12000 games",
            "selfplay_batch_size": "checkpoints/train_run.log: batch size 64, backend=rust",
        },
    }
    digest = write_immutable_branch_config(path, config)
    state.update({"branch_config": str(path), "branch_config_hash": digest,
                  "naming_series": "G", "next_generation_number": 1,
                  "next_schedule_iteration": 53})
    store.save_run_state(state)
    return path, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--repo", type=Path, required=True)
    a = p.parse_args()
    path, digest = create(a.root, a.run_id, a.repo)
    print(json.dumps({"path": str(path), "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
