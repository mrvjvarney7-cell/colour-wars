"""Diagnostic epoch snapshots from the immutable official G3 replay.

This module never writes official models, aliases, run state, or self-play.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from colourwars.env import MAX_PLAYERS
from colourwars.experiment import (
    ExperimentStore,
    atomic_json_write,
    atomic_torch_write,
    checkpoint_content_hash,
    load_into_training,
    make_checkpoint_bundle,
)
from colourwars.network import ColourWarsNet
from colourwars.parameter_diagnostics import movement
from colourwars.train import ReplayDataset, train_epoch

RUN_ID = "cap1200-v2-from-legacy-iter52"
NAMESPACE = "g3-epoch-sweep"
SEED = 103002
POSITIONS = 2_541_521
GAMES = 12_000


def _players(example) -> int:
    return int(np.argmax(example.state[MAX_PLAYERS + 2:MAX_PLAYERS + 5, 0, 0])) + 2


def _steps(optimizer) -> list[int]:
    return sorted({
        int(v["step"].item() if torch.is_tensor(v["step"]) else v["step"])
        for v in optimizer.state.values() if "step" in v
    })


def run(root: Path) -> dict:
    store = ExperimentStore(root)
    base = root / "diagnostics" / NAMESPACE
    manifest_path = base / "manifest.json"
    state = store.load_run_state(RUN_ID)
    if state.get("active_attempt") is not None or state.get("next_generation_number") != 4:
        raise RuntimeError("official G3 attempt is not complete and idle")
    roles = {r: store.load_checkpoint(r) for r in
             ("learner_latest", "evaluation_champion", "production")}
    if roles["learner_latest"].get("generation_label") != "G3":
        raise RuntimeError("learner_latest is not G3")
    if roles["evaluation_champion"].get("generation_label") != "G1":
        raise RuntimeError("evaluation_champion is not G1")
    if roles["production"]["model_id"] != "legacy-iter36-champion-cap300":
        raise RuntimeError("production is not I36")
    official = roles["learner_latest"]
    parent = roles["evaluation_champion"]
    segment = Path(official["replay_metadata"]["segments"][0])
    outputs = [base / f"EXP-G3-E{epoch}.pt" for epoch in range(1, 4)]
    outputs.append(base / "EXP-G3-E4-REPRO.pt")
    if manifest_path.exists() or any(p.exists() for p in outputs):
        raise FileExistsError("epoch-sweep namespace already contains artifacts")
    base.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "diagnostic_only": True, "promotion_eligible": False,
        "official_lineage": False, "purpose": "G3 training-exposure epoch sweep",
        "parent": {k: parent[k] for k in ("model_id", "model_content_hash", "checkpoint_content_hash")},
        "official_g3": {k: official[k] for k in ("model_id", "model_content_hash", "checkpoint_content_hash")},
        "replay": {"path": str(segment.resolve()), "games": GAMES, "positions": POSITIONS,
                   "sha256": official["replay_metadata"]["segment_sha256"], "two_player_only": True},
        "training": {"continuous_trajectory": True, "epochs": 4, "batch_size": 64,
                     "learning_rate": .0007, "seed": SEED, "shuffle": True,
                     "symmetry_augmentation": "random-on-access D4", "optimizer": "Adam continuity from G1",
                     "losses": "official G3 unchanged"},
        "outputs": [str(p.resolve()) for p in outputs], "created_at": time.time(),
    }
    atomic_json_write(manifest_path, manifest)

    seg = torch.load(segment, map_location="cpu", weights_only=False)
    games = seg["games"]
    if len(games) != GAMES or sum(map(len, games)) != POSITIONS:
        raise RuntimeError("official replay count mismatch")
    if any(_players(e) != 2 for game in games for e in game):
        raise RuntimeError("official replay is not pure 2p")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ColourWarsNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=1e-4)
    load_into_training(parent, net, opt)
    for group in opt.param_groups:
        group["lr"] = .0007
    starting_steps = _steps(opt)
    random.seed(SEED); np.random.seed(SEED % 2**32); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    flat = [e for game in games for e in game]
    loader = DataLoader(ReplayDataset(flat, symmetry_augment=True), batch_size=64, shuffle=True)
    replay = [{"source_model_id": parent["model_id"], "attempt_id": 3,
               "segment": str(segment.resolve()), "game_index": i,
               "num_players": 2, "examples": game} for i, game in enumerate(games)]
    metrics, snapshots = [], []
    previous_state = parent["model_state"]
    overall_start = time.time()
    for epoch, out in enumerate(outputs, 1):
        started = time.time()
        metric = train_epoch(net, loader, opt, device)
        metric.update(epoch=epoch, runtime_seconds=time.time() - started,
                      learning_rate=.0007, optimizer_updates=metric["batches"])
        metrics.append(metric)
        label = f"EXP-G3-E{epoch}" if epoch < 4 else "EXP-G3-E4-REPRO"
        current_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        distances = {"from_g1": movement(parent["model_state"], current_state),
                     "from_previous_epoch": movement(previous_state, current_state)}
        bundle = make_checkpoint_bundle(
            net=net, optimizer=opt, run_id="diagnostic-g3-epoch-sweep", attempt_id=epoch,
            learner_generation=epoch, parent=parent,
            training_config={"diagnostic_only": True, "promotion_eligible": False,
                "official_lineage": False, "epochs_completed": epoch, "batch_size": 64,
                "symmetry_augment": True, "optimizer": "Adam", "optimizer_continuity": "exact G1 state",
                "lr": .0007, "seed": SEED, "continuous_trajectory": True},
            selfplay_config={"new_selfplay": False, "games": GAMES, "two_player_only": True,
                "simulations": 100, "backend": "rust", "cap": 1200, "segment": str(segment.resolve())},
            evaluation_config={"diagnostic_only": True, "promotion_eligible": False, "player_count": 2,
                "simulations": 100, "cap": 1200, "paired_bootstrap": True},
            replay=replay, replay_metadata={"schema_version": 2, "game_count": GAMES,
                "position_count": POSITIONS, "two_player_only": True,
                "player_count_positions": {"2": POSITIONS, "3": 0, "4": 0},
                "segments": [str(segment.resolve())],
                "segment_sha256": official["replay_metadata"]["segment_sha256"]},
            repo_root=Path(__file__).resolve().parents[2], model_id=label,
            training_metrics={"epochs": list(metrics), "optimizer_updates": sum(m["batches"] for m in metrics),
                "starting_adam_steps": starting_steps, "ending_adam_steps": _steps(opt),
                "runtime_seconds": time.time() - overall_start, "nan_inf": False,
                "parameter_movement": distances},
            training_regime="diagnostic-g3-epoch-sweep-not-official",
            active_run_regime="diagnostic-g3-epoch-sweep-not-official",
            generation_label=label, parent_generation_label="G1", naming_series="EXP",
            schedule_iteration=55)
        bundle.update(diagnostic_only=True, promotion_eligible=False, official_lineage=False,
                      two_player_only=True, regime_identifier="diagnostic-g3-epoch-sweep")
        bundle["checkpoint_content_hash"] = checkpoint_content_hash(bundle)
        atomic_torch_write(out, bundle)
        snapshot = {"epoch": epoch, "model_id": label,
                    "model_content_hash": bundle["model_content_hash"],
                    "checkpoint_content_hash": bundle["checkpoint_content_hash"],
                    "optimizer_steps": _steps(opt), "metric": metric,
                    "parameter_movement": distances, "path": str(out.resolve())}
        snapshots.append(snapshot)
        atomic_json_write(base / "training-progress.json", {"schema_version": 1,
            "diagnostic_only": True, "promotion_eligible": False, "official_lineage": False,
            "snapshots": snapshots})
        print(json.dumps({k: snapshot[k] for k in ("epoch", "model_id", "model_content_hash",
                                                   "checkpoint_content_hash", "optimizer_steps", "metric")}), flush=True)
        previous_state = current_state
    return {"snapshots": snapshots, "official_g3_model_hash": official["model_content_hash"],
            "e4_exact_model_match": snapshots[-1]["model_content_hash"] == official["model_content_hash"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root), indent=2, default=str))


if __name__ == "__main__":
    main()
