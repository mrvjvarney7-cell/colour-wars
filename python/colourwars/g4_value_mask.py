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
import copy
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
from colourwars.replay_pack import PackedReplayDataset, pack_paths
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
    """Locate the replay segment, preferring the copy inside the store we were
    pointed at over the absolute path recorded when the manifest was written
    (the store lived on D: then, and that copy still exists on this machine).

    Not cosmetic: measured 2026-12-11, the D: copy reads at ~127 MB/s against
    ~4.9 GB/s for the store-local copy, and this file is 6.4GB read twice -
    once to verify its hash, once to load it. The hash check below proves the
    two copies are the same data either way, so preferring the fast one costs
    nothing in provenance."""
    name = Path(recorded).name
    local = store.root / "selfplay" / run_id / name
    if local.exists():
        return local
    recorded_path = Path(recorded)
    if recorded_path.exists():
        return recorded_path
    raise FileNotFoundError(f"replay segment not found as {local} nor {recorded_path}")


def run(root: Path, verify_segment_hash: bool = True, arm_filter: str | None = None,
        pack_dir: Path | None = None, *, arms: tuple = ARMS, namespace: str = NAMESPACE,
        purpose: str | None = None, hypothesis: str | None = None,
        read_mode: str = "mmap") -> dict:
    """`arms`/`namespace`/`purpose`/`hypothesis` exist so follow-up diagnostics
    (g4_followup.py) reuse this exact training path instead of a copy of it.
    Their defaults reproduce G4 stage 1 exactly. An arm may carry its own
    "seed"; without one it uses SEED, as every stage-1 arm does."""
    store = ExperimentStore(root)
    base = root / "diagnostics" / namespace
    regime = f"diagnostic-{namespace}"

    state = store.load_run_state(RUN_ID)
    if state is None:
        # Overwhelmingly means --root points somewhere that isn't the store
        # (a relative path resolved against the wrong working directory, say).
        # Worth naming explicitly: the bare .get() below reported this as
        # AttributeError: 'NoneType' has no attribute 'get', which says
        # nothing about the actual mistake.
        raise RuntimeError(f"no run state for {RUN_ID!r} under {store.root} - "
                           f"is --root the experiment store? expected "
                           f"{store.run_state_path(RUN_ID)}")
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
    manifest_path = base / "manifest.json"
    base.mkdir(parents=True, exist_ok=True)

    # Resumable by arm. Each arm's checkpoint is written atomically as it
    # finishes, so an interrupted run keeps whatever it completed; re-running
    # skips those and does the rest. Refusing the whole namespace because a
    # previous attempt got as far as declaring its manifest would mean
    # deleting a declared-before-execution record to make progress, which is
    # exactly the kind of provenance edit this store exists to prevent.
    selected = [a for a in arms if arm_filter in (None, "all", a["arm"])]
    if not selected:
        raise ValueError(f"no arm matches {arm_filter!r}; choose from {[a['arm'] for a in arms]} or 'all'")
    pending = [(a, base / f"{a['label']}.pt") for a in selected
               if not (base / f"{a['label']}.pt").exists()]
    already = [a["arm"] for a in selected if (base / f"{a['label']}.pt").exists()]
    if already:
        print(json.dumps({"stage": "resume", "arms_already_complete": already,
                          "arms_pending": [a["arm"] for a, _ in pending]}), flush=True)
    if not pending:
        return {"stage": "nothing-to-do", "arms_already_complete": already}

    expected_hash = official["replay_metadata"]["segment_sha256"]
    observed_hash = _sha256(segment) if verify_segment_hash else None
    if verify_segment_hash and observed_hash != expected_hash:
        raise RuntimeError(f"replay segment hash mismatch: {observed_hash} != {expected_hash}")

    manifest = {
        "schema_version": 1, "diagnostic_only": True, "promotion_eligible": False,
        "official_lineage": False, "declared_before_execution": True,
        "purpose": purpose or "G4 stage 1: value-loss masking ablation (see G4_PREREGISTRATION.md)",
        "hypothesis": hypothesis or ("pure-2p value targets leave slots n..MAX_PLAYERS-1 identically zero while "
                       "train_epoch's mean-reduced MSE averages over all of them, halving the "
                       "effective weight on live value signal and spending value-head capacity on "
                       "a constant-zero objective"),
        "parent": {k: parent[k] for k in ("model_id", "model_content_hash", "checkpoint_content_hash")},
        "official_g3": {k: official[k] for k in ("model_id", "model_content_hash", "checkpoint_content_hash")},
        "control_arm": CONTROL,
        "arms": [dict(a) for a in arms],
        "replay": {"path": str(segment.resolve()), "recorded_path": official["replay_metadata"]["segments"][0],
                   "games": GAMES, "positions": POSITIONS, "sha256": expected_hash,
                   "sha256_verified": bool(verify_segment_hash), "two_player_only": True},
        "dataset_source_note": "objects or packed-memmap; see replay_pack.py",
        "training": {"epochs_per_arm": 1, "batch_size": 64, "learning_rate": LR, "seed": SEED,
                     "shuffle": True, "symmetry_augmentation": "random-on-access D4",
                     "optimizer": "Adam continuity from G1",
                     "identical_to_control_except": ("value loss only" if namespace == NAMESPACE
                                                    else "see each arm's mask, scale and seed")},
        "outputs": [str((base / f"{a['label']}.pt").resolve()) for a in arms],
        "created_at": time.time(),
    }
    reused_declaration = manifest_path.exists()
    if reused_declaration:
        # The pre-declaration stands as written. Confirm this run is still the
        # experiment that was declared, then leave the record alone.
        declared = json.loads(manifest_path.read_text(encoding="utf-8"))
        for field in ("hypothesis", "control_arm"):
            if declared.get(field) != manifest[field]:
                raise RuntimeError(f"declared manifest {field} differs from this run's - "
                                   "refusing to silently supersede a pre-declaration")
        if [a["arm"] for a in declared.get("arms", [])] != [a["arm"] for a in arms]:
            raise RuntimeError("declared manifest arms differ from this run's")
        if declared["replay"]["sha256"] != manifest["replay"]["sha256"]:
            raise RuntimeError("declared manifest pins a different replay segment")
    else:
        atomic_json_write(manifest_path, manifest)
    print(json.dumps({"stage": "manifest", "segment": str(segment),
                      "reused_existing_declaration": reused_declaration,
                      "segment_sha256_verified": bool(verify_segment_hash)}), flush=True)

    # Prefer the packed memmap form when it exists. Not a convenience: holding
    # this segment as 2.5M TrainingExample objects drove system commit to
    # 35.9GB against a 39.2GB limit on this 15.9GB machine, which is permanent
    # paging - 81s of CPU in 33 minutes, GPU at 2%, no training progress at
    # all. See replay_pack.py, whose tests assert the packed form is
    # interchangeable with the object path for the same index and RNG state.
    pack_dir = pack_dir or segment.with_suffix(".packed")
    if pack_paths(pack_dir)["index"].exists():
        dataset_source = "packed-memmap"
        dataset = PackedReplayDataset(pack_dir, symmetry_augment=True, read_mode=read_mode)
        pack_index = dataset.index
        if pack_index["positions"] != POSITIONS or pack_index["games"] != GAMES:
            raise RuntimeError(f"packed replay counts {pack_index['games']}/{pack_index['positions']} "
                               f"!= expected {GAMES}/{POSITIONS}")
        if pack_index.get("segment_sha256") not in (None, expected_hash):
            raise RuntimeError("packed replay was built from a different segment")
        # The full pure-2p scan already passed on the objects; this re-checks a
        # stride of the packed arrays so a packing fault cannot slip through
        # alongside the per-game witness hashes the pack records.
        onehot = dataset.states[::4999, MAX_PLAYERS + 2:MAX_PLAYERS + 5, 0, 0]
        if not np.all(np.argmax(onehot, axis=1) == 0):
            raise RuntimeError("packed replay is not pure 2p")
        replay = [{"source_model_id": parent["model_id"], "attempt_id": 3,
                   "segment": str(segment.resolve()), "game_index": i, "num_players": 2}
                  for i in range(GAMES)]
        print(json.dumps({"stage": "replay-ready", "source": dataset_source,
                          "pack_dir": str(pack_dir), "games": GAMES,
                          "positions": pack_index["positions"]}), flush=True)
    else:
        dataset_source = "objects"
        seg = torch.load(segment, map_location="cpu", weights_only=False)
        games = seg["games"]
        if len(games) != GAMES or sum(map(len, games)) != POSITIONS:
            raise RuntimeError("official replay count mismatch")
        if any(_players(e) != 2 for game in games for e in game):
            raise RuntimeError("official replay is not pure 2p")
        flat = [e for game in games for e in game]
        dataset = ReplayDataset(flat, symmetry_augment=True)
        replay = [{"source_model_id": parent["model_id"], "attempt_id": 3,
                   "segment": str(segment.resolve()), "game_index": i,
                   "num_players": 2, "examples": game} for i, game in enumerate(games)]
        print(json.dumps({"stage": "replay-ready", "source": dataset_source,
                          "games": len(games), "positions": len(flat)}), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snapshots = []
    overall_start = time.time()

    for arm, out in pending:
        net = ColourWarsNet().to(device)
        opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=1e-4)
        # Deep-copy G1's optimizer state per arm. Adam's load_state_dict keeps
        # CPU `step` tensors by reference, so the previous arm's in-place step
        # increments leaked into the shared parent dict: in one process, S1
        # started at Adam step 76,184 instead of 36,472. (Numerically inert
        # here - bias correction is 1.0 in float32 at either count - but each
        # arm must start from exactly G1's state.)
        load_into_training({**parent, "optimizer_state": copy.deepcopy(parent["optimizer_state"])},
                           net, opt)
        for group in opt.param_groups:
            group["lr"] = LR
        starting_steps = _steps(opt)

        # Re-seeded per arm, so every arm draws the same shuffle order and the
        # same D4 augmentations as every other arm and as the A0 control.
        seed = arm.get("seed", SEED)
        random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        started = time.time()
        metric = train_epoch(net, loader, opt, device,
                             value_loss_mask=arm["value_loss_mask"],
                             value_loss_scale=arm["value_loss_scale"])
        metric.update(epoch=1, runtime_seconds=time.time() - started, learning_rate=LR,
                      optimizer_updates=metric["batches"], arm=arm["arm"])

        current_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        distances = {"from_g1": movement(parent["model_state"], current_state)}
        bundle = make_checkpoint_bundle(
            net=net, optimizer=opt, run_id=regime, attempt_id=1,
            learner_generation=1, parent=parent,
            training_config={"diagnostic_only": True, "promotion_eligible": False,
                "official_lineage": False, "epochs_completed": 1, "batch_size": 64,
                "symmetry_augment": True, "optimizer": "Adam",
                "optimizer_continuity": "exact G1 state", "lr": LR, "seed": seed,
                "arm": arm["arm"], "value_loss_mask": arm["value_loss_mask"],
                "value_loss_scale": arm["value_loss_scale"], "intent": arm["intent"]},
            selfplay_config={"new_selfplay": False, "games": GAMES, "two_player_only": True,
                "simulations": 100, "backend": "rust", "cap": 1200, "segment": str(segment.resolve()),
                "dataset_source": dataset_source,
                "packed_read_mode": read_mode if dataset_source == "packed-memmap" else None},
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
            training_regime=f"{regime}-not-official",
            active_run_regime=f"{regime}-not-official",
            generation_label=arm["label"], parent_generation_label="G1", naming_series="EXP",
            schedule_iteration=55)
        bundle.update(diagnostic_only=True, promotion_eligible=False, official_lineage=False,
                      two_player_only=True, regime_identifier=regime)
        bundle["checkpoint_content_hash"] = checkpoint_content_hash(bundle)
        atomic_torch_write(out, bundle)

        snapshot = {"arm": arm["arm"], "model_id": arm["label"],
                    "value_loss_mask": arm["value_loss_mask"], "value_loss_scale": arm["value_loss_scale"],
                    "seed": seed, "model_content_hash": bundle["model_content_hash"],
                    "checkpoint_content_hash": bundle["checkpoint_content_hash"],
                    "optimizer_steps": _steps(opt), "metric": metric,
                    "parameter_movement": distances, "path": str(out.resolve())}
        snapshots.append(snapshot)
        progress_path = base / "training-progress.json"
        existing = []
        if progress_path.exists():
            existing = [s for s in json.loads(progress_path.read_text(encoding="utf-8")).get("snapshots", [])
                        if s.get("arm") not in {x["arm"] for x in snapshots}]
        atomic_json_write(progress_path, {"schema_version": 1,
            "diagnostic_only": True, "promotion_eligible": False, "official_lineage": False,
            "control_arm": CONTROL, "snapshots": existing + snapshots})
        print(json.dumps({k: snapshot[k] for k in
                          ("arm", "model_id", "model_content_hash", "metric")}), flush=True)

    hashes = {s["arm"]: s["model_content_hash"] for s in snapshots}
    return {"snapshots": [{k: s[k] for k in ("arm", "model_id", "model_content_hash", "metric")}
                          for s in snapshots],
            "arms_already_complete": already,
            "total_runtime_seconds": time.time() - overall_start,
            "arms_differ": len(set(hashes.values())) == len(hashes)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--skip-segment-hash", action="store_true",
                        help="skip the 6.4GB replay hash verification (default: verify)")
    parser.add_argument("--pack-dir", type=Path, default=None,
                        help="packed memmap replay directory (default: <segment>.packed). Used "
                             "when it exists; see replay_pack.py")
    parser.add_argument("--arm", default="all", choices=[a["arm"] for a in ARMS] + ["all"],
                        help="run a single arm (~1h) instead of all of them; arms already "
                             "written are skipped either way, so this is resumable")
    args = parser.parse_args()
    print(json.dumps(run(args.root, verify_segment_hash=not args.skip_segment_hash,
                         arm_filter=args.arm, pack_dir=args.pack_dir), indent=2, default=str))


if __name__ == "__main__":
    main()
