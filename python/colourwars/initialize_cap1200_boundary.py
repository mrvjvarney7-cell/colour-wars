"""Idempotently establish the explicit cap-1200 learner/champion/production roles."""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import torch

from colourwars.experiment import (
    ExperimentStore, atomic_json_write, load_legacy_weights, make_checkpoint_bundle,
)
from colourwars.network import ColourWarsNet
from colourwars.regime import (
    EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS, HARD_MOVE_CAP_DEFAULT,
    LEGACY_CAP300_TERMINATION_SEMANTICS, LEGACY_CAP300_TRAINING_REGIME,
    TRAINING_REGIME_VERSION,
)

EXPECTED = {
    "iter52_artifact": "88369c008418c16b6ddf0d59700c63062d2f3f9e38658b4608d3ab46a9e0ce03",
    "iter52_model": "d416c7547fb0b6f0e621ea2aaf400bdf593b9794a21f226325940f619b023021",
    "best_artifact": "2ac8c71e26d656144b4fc80833bc78f21db29a554d6e9ff721e0261b9b616182",
    "best_model": "c413aaa59ca28ee96d6c58613ef6a357d3977ca4f26f0d17c4235a92dff6ef3c",
}


def _artifact_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize(root: Path, iter52: Path, best: Path, diagnostic: Path, *, smoke=False):
    store = ExperimentStore(root)
    run_id = "smoke-cap1200-v2" if smoke else "cap1200-v2-from-legacy-iter52"
    training = {"epochs": 1 if smoke else 4, "batch_size": 16 if smoke else 64, "lr": 1e-3,
                "lr_decay_gamma": .7, "lr_decay_every": 10, "lr_decay_start_iteration": 41,
                "symmetry_augment": True, "replay_buffer_games": 12 if smoke else 200,
                "allow_nondeterministic": False}
    selfplay = {"games_per_iter": 6 if smoke else 20, "simulations": 100,
                "selfplay_batch_size": 6 if smoke else 32, "selfplay_backend": "rust", "seed": 0,
                "selfplay_max_moves": HARD_MOVE_CAP_DEFAULT,
                "game_termination_semantics": GAME_TERMINATION_SEMANTICS,
                "training_regime": TRAINING_REGIME_VERSION}
    evaluation = {"eval_games": 1 if smoke else 100, "eval_openings": 4 if smoke else 100,
                  "opening_plies": 8, "opening_temperature": .5, "eval_simulations": 100,
                  "eval_max_moves": HARD_MOVE_CAP_DEFAULT, "eval_backend": "rust", "eval_batch_size": 64,
                  "max_eval_cap_rate": .35, "eval_bootstrap_samples": 10_000,
                  "eval_confidence": .95, "promotion_practical_margin": 0.0,
                  "evaluation_semantics": EVALUATION_SEMANTICS_VERSION,
                  "game_termination_semantics": GAME_TERMINATION_SEMANTICS}
    sources = [("legacy-iter52-cap300", iter52, "learner_latest", 52),
               ("legacy-iter36-champion-cap300", best, "evaluation_champion", 36)]
    bundles = {}
    for model_id, path, role, legacy_iteration in sources:
        weights, legacy = load_legacy_weights(path)
        artifact = _artifact_hash(path)
        expected_artifact = EXPECTED["iter52_artifact" if legacy_iteration == 52 else "best_artifact"]
        expected_model = EXPECTED["iter52_model" if legacy_iteration == 52 else "best_model"]
        if artifact != expected_artifact or legacy["model_content_hash"] != expected_model:
            raise ValueError(f"verified legacy identity mismatch for {path}")
        legacy.update({"artifact_sha256": artifact, "legacy_iteration": legacy_iteration,
                       "training_regime": LEGACY_CAP300_TRAINING_REGIME,
                       "training_max_moves": 300, "ancestry": "incomplete/unknown"})
        net=ColourWarsNet(); net.load_state_dict(weights)
        optimizer=torch.optim.Adam(net.parameters(),lr=training["lr"],weight_decay=1e-4)
        bundle=make_checkpoint_bundle(
            net=net, optimizer=optimizer, run_id=run_id, attempt_id=0,
            learner_generation=0, parent=None, training_config=training,
            selfplay_config=selfplay, evaluation_config=evaluation, replay=[],
            replay_metadata={"schema_version":1,"game_count":0,"segments":[]},
            repo_root=Path(__file__).resolve().parents[2], legacy_source=legacy,
            model_id=model_id, training_regime=LEGACY_CAP300_TRAINING_REGIME,
            active_run_regime=TRAINING_REGIME_VERSION,
            model_training_termination_semantics=LEGACY_CAP300_TERMINATION_SEMANTICS,
        )
        path_out=store.model_path(model_id)
        if path_out.exists(): bundle=store.load_checkpoint(model_id)
        else: store.save_checkpoint(bundle)
        if not (store.aliases/f"{role}.json").exists(): store.update_alias(role,bundle)
        bundles[role]=bundle
    if not (store.aliases/"production.json").exists():
        store.update_alias("production",bundles["evaluation_champion"])
    if store.load_run_state(run_id) is None:
        store.save_run_state({"run_id":run_id,"next_attempt_id":1,"active_attempt":None,
                              "active_run_regime":TRAINING_REGIME_VERSION,"diagnostic_smoke":smoke})
    boundary = {
        "schema_version":1,"event":"training_evaluation_regime_boundary","run_id":run_id,
        "diagnostic_smoke":smoke,"previous_cap":300,"new_cap":HARD_MOVE_CAP_DEFAULT,
        "previous_termination_semantics":LEGACY_CAP300_TERMINATION_SEMANTICS,
        "new_termination_semantics":GAME_TERMINATION_SEMANTICS,
        "training_regime":TRAINING_REGIME_VERSION,"evaluation_semantics":EVALUATION_SEMANTICS_VERSION,
        "reason":"37/39 ply-300 unresolved trajectories resolved naturally by ply 1200",
        "evidence":{"unresolved_at_300":39,"resolved_by_1200":37,"unresolved_at_600":17,
                    "exact_repetitions":0,"diagnostic_path":str(diagnostic.resolve()),
                    "diagnostic_sha256":_artifact_hash(diagnostic)},
        "learner_latest":bundles["learner_latest"]["model_id"],
        "evaluation_champion":bundles["evaluation_champion"]["model_id"],
        "production":bundles["evaluation_champion"]["model_id"],"created_at":time.time(),
        "code_revision":bundles["learner_latest"]["runtime"]["git_revision"],
        "imported_models":{
            "learner_latest":{"model_id":bundles["learner_latest"]["model_id"],
                "model_content_hash":bundles["learner_latest"]["model_content_hash"],
                "checkpoint_content_hash":bundles["learner_latest"]["checkpoint_content_hash"]},
            "evaluation_champion":{"model_id":bundles["evaluation_champion"]["model_id"],
                "model_content_hash":bundles["evaluation_champion"]["model_content_hash"],
                "checkpoint_content_hash":bundles["evaluation_champion"]["checkpoint_content_hash"]}},
        "value_semantics_note":"many formerly neutral capped trajectories can now receive terminal outcomes",
    }
    boundary_path=store.runs/run_id/"regime-boundary.json"
    if boundary_path.exists():
        existing=__import__("json").loads(boundary_path.read_text())
        existing.setdefault("code_revision",boundary["code_revision"])
        existing.setdefault("imported_models",boundary["imported_models"])
        boundary=existing
    atomic_json_write(boundary_path,boundary)
    return store,bundles,boundary_path


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--iter52",type=Path,required=True)
    p.add_argument("--best",type=Path,required=True);p.add_argument("--diagnostic",type=Path,required=True);p.add_argument("--smoke",action="store_true")
    a=p.parse_args();store,bundles,boundary=initialize(a.root,a.iter52,a.best,a.diagnostic,smoke=a.smoke)
    print(boundary);print({role:b["model_id"] for role,b in bundles.items()})
if __name__=="__main__":main()
