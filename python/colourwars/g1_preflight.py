"""Read-only readiness check for the first trustworthy learner generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from colourwars.experiment import ExperimentStore
from colourwars.gseries import generation_label, load_branch_config
from colourwars.train import lr_for_iteration


def inspect(root: Path, run_id: str) -> dict:
    store = ExperimentStore(root)
    learner = store.load_checkpoint("learner_latest")
    champion = store.load_checkpoint("evaluation_champion")
    production = store.load_checkpoint("production")
    state = store.load_run_state(run_id)
    errors = []
    if learner["model_id"] != "legacy-iter52-cap300": errors.append("learner_latest is not I52")
    if champion["model_id"] != "legacy-iter36-champion-cap300": errors.append("champion is not I36")
    if production["model_id"] != "legacy-iter36-champion-cap300": errors.append("production is not I36")
    if state is None: errors.append("run state missing")
    elif state.get("active_attempt") is not None or state.get("next_attempt_id") != 1:
        errors.append("attempt 1 is not clean/unallocated")
    config = load_branch_config(Path(state["branch_config"])) if state and state.get("branch_config") else None
    if config is None: errors.append("immutable branch configuration missing")
    else:
        if config["configuration_hash"] != state.get("branch_config_hash"):
            errors.append("branch configuration hash does not match run state")
        expected = {"games_per_generation": 1500, "replay_buffer_games": 12000,
                    "selfplay_batch_size": 64, "selfplay_max_moves": 1200,
                    "evaluation_max_moves": 1200}
        for key, value in expected.items():
            if config["authoritative_config"].get(key) != value:
                errors.append(f"{key} is not {value}")
    schedule_iteration = state.get("next_schedule_iteration") if state else None
    lr = None if config is None else lr_for_iteration(
        config["authoritative_config"]["base_learning_rate"], schedule_iteration,
        config["authoritative_config"]["lr_decay_origin"],
        config["authoritative_config"]["lr_decay_every"],
        config["authoritative_config"]["lr_decay_gamma"],
    )
    return {"status": "READY TO TRAIN G1" if not errors else "BLOCKED", "errors": errors,
            "lineage": "I52 -> G1", "generation_number": state.get("next_generation_number") if state else None,
            "generation_label": generation_label(state["next_generation_number"]) if state else None,
            "parent_generation_label": "I52", "schedule_iteration": schedule_iteration,
            "initial_learning_rate": lr, "replay_games": learner["replay_metadata"]["game_count"],
            "replay_capacity_games": config["authoritative_config"]["replay_buffer_games"] if config else None,
            "next_attempt_id": state.get("next_attempt_id") if state else None,
            "active_attempt": state.get("active_attempt") if state else None,
            "branch_config": state.get("branch_config") if state else None,
            "branch_config_hash": state.get("branch_config_hash") if state else None}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--root", type=Path, required=True); p.add_argument("--run-id", required=True)
    a = p.parse_args(); result = inspect(a.root, a.run_id); print(json.dumps(result, indent=2))
    if result["errors"]: raise SystemExit(1)


if __name__ == "__main__": main()
