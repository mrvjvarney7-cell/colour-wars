"""G4 stage 1: value-loss-masking ablation on the immutable official G3 replay.

Pre-registered in G4_PREREGISTRATION.md. Trains one epoch from G1 per arm,
on the identical existing replay - no new self-play - varying only what the
value MSE is averaged over:

    A1  mask="live", scale=1.0   removes the dead-slot objective AND doubles
                                 the weight on live value signal
    A2  mask="live", scale=0.5   removes the dead-slot objective at the
                                 per-live-slot weight "none" already had

The control arm A0 is NOT re-run here: the epoch sweep's EXP-G3-E1 is
already exactly it (same parent, same replay, same seed, same optimizer
continuity, same LR, one epoch, mask="none"), and it scored 0.4925.

Every arm re-seeds identically before building its loader, so both arms see
the same shuffle order and the same random D4 augmentation draws. The value
loss is the only difference.

This module never writes official models, aliases, run state, or self-play.

Run with:
    python -m colourwars.g4_value_mask --root <experiment root>
"""
from __future__ import annotations

import argparse
import hashlib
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
NAMESPACE = "g4-value-mask"
SEED = 103002          # the epoch sweep's seed, so A1/A2 match the A0 control
LR = 0.0007            # G1's decayed rate at schedule iteration 55
POSITIONS = 2_541_521
GAMES = 12_000
CONTROL = {"model_id": "EXP-G3-E1", "value_loss_mask": "none", "value_loss_scale": 1.0,
           "paired_score_vs_g1": 0.4925, "evaluation_id": "g3-sweep-e1-vs-g1-common"}

ARMS = (
    {"label": "EXP-G4-A1", "arm": "A1", "value_loss_mask": "live", "value_loss_scale": 1.0,
     "intent": "remove the dead-slot objective and double live value weight"},
    {"label": "EXP-G4-A2", "arm": "A2", "value_loss_mask": "live", "value_loss_scale": 0.5,
     "intent": "remove the dead-slot objective at unchanged live value weight"},
)


def _players(example) -> int:
    return int(np.argmax(example.state[MAX_PLAYERS + 2:MAX_PLAYERS + 5, 0, 0])) + 2


def _steps(optimizer) -> list[int]:
    return sorted({
        int(v["step"].item() if torch.is_tensor(v["step"]) else v["step"])
        for v in optimizer.state.values() if "step" in v
    })


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _resolve_segment(recorded: str, store: ExperimentStore, run_id: str) -> Path:
    """The manifest records the absolute path the store had when it was
    written (it lived on D: then). Same filename, same verified hash."""
    path = Path(recorded)
    if path.exists():
        return path
    local = store.root / "selfplay" / run_id / path.name
    if not local.exists():
        raise FileNotFoundError(f"replay segment not found as {path} nor {local}")
    return local


def run(root: Path, verify_segment_hash: bool = True) -> dict:
    store = ExperimentStore(root)
    base = root / "diagnostics" / NAMESPACE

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

    official, parent = roles["learner_latest"], roles["evaluation_champion"]
    segment = _resolve_segment(official["replay_metadata"]["segments"][0], store, RUN_ID)
    outputs = [base / f"{arm['label']}.pt" for arm in ARMS]
    manifest_path = base / "manifest.json"
    if manifest_path.exists() or any(p.exists() for p in outputs):
        raise FileExistsError(f"{NAMESPACE} namespace already contains artifacts")
    base.mkdir(parents=True, exist_ok=True)

    expected_hash = official["replay_metadata"]["segment_sha256"]
    observed_hash = _sha256(segment) if verify_segment_hash else None
    if verify_segment_hash and observed_hash != expected_hash:
        raise RuntimeError(f"replay segment hash mismatch: {observed_hash} != {expected_hash}")

    manifest = {
        "schema_version": 1, "diagnostic_only": True, "promotion_eligible": False,
        "official_lineage": False, "declared_before_execution": True,
        "purpose": "G4 stage 1: value-loss masking ablation (see G4_PREREGISTRATION.md)",
        "hypothesis": ("pure-2p value targets leave slots n..MAX_PLAYERS-1 identically zero while "
                       "train_epoch's mean-reduced MSE averages over all of them, halving the "
                       "effective weight on live value signal and spending value-head capacity on "
                       "a constant-zero objective"),
        "parent": {k: parent[k] for k in ("model_id", "model_content_hash", "checkpoint_content_hash")},
        "official_g3": {k: official[k] for k in ("model_id", "model_content_hash", "checkpoint_content_hash")},
        "control_arm": CONTROL,
        "arms": [dict(a) for a in ARMS],
        "replay": {"path": str(segment.resolve()), "recorded_path": official["replay_metadata"]["segments"][0],
                   "games": GAMES, "positions": POSITIONS, "sha256": expected_hash,
                   "sha256_verified": bool(verify_segment_hash), "two_player_only": True},
        "training": {"epochs_per_arm": 1, "batch_size": 64, "learning_rate": LR, "seed": SEED,
                     "shuffle": True, "symmetry_augmentation": "random-on-access D4",
                     "optimizer": "Adam continuity from G1",
                     "identical_to_control_except": "value loss only"},
        "outputs": [str(p.resolve()) for p in outputs], "created_at": time.time(),
    }
    atomic_json_write(manifest_path, manifest)
    print(json.dumps({"stage": "manifest", "segment": str(segment),
                      "segment_sha256_verified": bool(verify_segment_hash)}), flush=True)

    seg = torch.load(segment, map_location="cpu", weights_only=False)
    games = seg["games"]
    if len(games) != GAMES or sum(map(len, games)) != POSITIONS:
        raise RuntimeError("official replay count mismatch")
    if any(_players(e) != 2 for game in games for e in game):
        raise RuntimeError("official replay is not pure 2p")
    flat = [e for game in games for e in game]
    replay = [{"source_model_id": parent["model_id"], "attempt_id": 3,
               "segment": str(segment.resolve()), "game_index": i,
               "num_players": 2, "examples": game} for i, game in enumerate(games)]
    print(json.dumps({"stage": "replay-loaded", "games": len(games), "positions": len(flat)}), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snapshots = []
    overall_start = time.time()

    for arm, out in zip(ARMS, outputs):
        net = ColourWarsNet().to(device)
        opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=1e-4)
        load_into_training(parent, net, opt)
        for group in opt.param_groups:
            group["lr"] = LR
        starting_steps = _steps(opt)

        # Re-seeded per arm, so every arm draws the same shuffle order and the
        # same D4 augmentations as every other arm and as the A0 control.
        random.seed(SEED); np.random.seed(SEED % 2**32); torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        loader = DataLoader(ReplayDataset(flat, symmetry_augment=True), batch_size=64, shuffle=True)

        started = time.time()
        metric = train_epoch(net, loader, opt, device,
                             value_loss_mask=arm["value_loss_mask"],
                             value_loss_scale=arm["value_loss_scale"])
        metric.update(epoch=1, runtime_seconds=time.time() - started, learning_rate=LR,
                      optimizer_updates=metric["batches"], arm=arm["arm"])

        current_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        distances = {"from_g1": movement(parent["model_state"], current_state)}
        bundle = make_checkpoint_bundle(
            net=net, optimizer=opt, run_id="diagnostic-g4-value-mask", attempt_id=1,
            learner_generation=1, parent=parent,
            training_config={"diagnostic_only": True, "promotion_eligible": False,
                "official_lineage": False, "epochs_completed": 1, "batch_size": 64,
                "symmetry_augment": True, "optimizer": "Adam",
                "optimizer_continuity": "exact G1 state", "lr": LR, "seed": SEED,
                "arm": arm["arm"], "value_loss_mask": arm["value_loss_mask"],
                "value_loss_scale": arm["value_loss_scale"], "intent": arm["intent"]},
            selfplay_config={"new_selfplay": False, "games": GAMES, "two_player_only": True,
                "simulations": 100, "backend": "rust", "cap": 1200, "segment": str(segment.resolve())},
            evaluation_config={"diagnostic_only": True, "promotion_eligible": False,
                "player_count": 2, "simulations": 100, "cap": 1200, "paired_bootstrap": True},
            replay=replay, replay_metadata={"schema_version": 2, "game_count": GAMES,
                "position_count": POSITIONS, "two_player_only": True,
                "player_count_positions": {"2": POSITIONS, "3": 0, "4": 0},
                "segments": [str(segment.resolve())], "segment_sha256": expected_hash},
            repo_root=Path(__file__).resolve().parents[2], model_id=arm["label"],
            training_metrics={"epochs": [metric], "optimizer_updates": metric["batches"],
                "starting_adam_steps": starting_steps, "ending_adam_steps": _steps(opt),
                "runtime_seconds": time.time() - started, "nan_inf": False,
                "parameter_movement": distances},
            training_regime="diagnostic-g4-value-mask-not-official",
            active_run_regime="diagnostic-g4-value-mask-not-official",
            generation_label=arm["label"], parent_generation_label="G1", naming_series="EXP",
            schedule_iteration=55)
        bundle.update(diagnostic_only=True, promotion_eligible=False, official_lineage=False,
                      two_player_only=True, regime_identifier="diagnostic-g4-value-mask")
        bundle["checkpoint_content_hash"] = checkpoint_content_hash(bundle)
        atomic_torch_write(out, bundle)

        snapshot = {"arm": arm["arm"], "model_id": arm["label"],
                    "value_loss_mask": arm["value_loss_mask"], "value_loss_scale": arm["value_loss_scale"],
                    "model_content_hash": bundle["model_content_hash"],
                    "checkpoint_content_hash": bundle["checkpoint_content_hash"],
                    "optimizer_steps": _steps(opt), "metric": metric,
                    "parameter_movement": distances, "path": str(out.resolve())}
        snapshots.append(snapshot)
        atomic_json_write(base / "training-progress.json", {"schema_version": 1,
            "diagnostic_only": True, "promotion_eligible": False, "official_lineage": False,
            "control_arm": CONTROL, "snapshots": snapshots})
        print(json.dumps({k: snapshot[k] for k in
                          ("arm", "model_id", "model_content_hash", "metric")}), flush=True)

    return {"snapshots": [{k: s[k] for k in ("arm", "model_id", "model_content_hash", "metric")}
                          for s in snapshots],
            "total_runtime_seconds": time.time() - overall_start,
            "arms_differ": snapshots[0]["model_content_hash"] != snapshots[1]["model_content_hash"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--skip-segment-hash", action="store_true",
                        help="skip the 6.4GB replay hash verification (default: verify)")
    args = parser.parse_args()
    print(json.dumps(run(args.root, verify_segment_hash=not args.skip_segment_hash),
                     indent=2, default=str))


if __name__ == "__main__":
    main()
