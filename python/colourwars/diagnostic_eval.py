"""Immutable, non-promotional paired evaluations for research diagnostics."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from colourwars.evaluate import _generate_distinct_random_openings, evaluate_vs_checkpoint_2p_paired
from colourwars.experiment import ExperimentStore, atomic_json_write
from colourwars.network import ColourWarsNet
from colourwars.regime import EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS


def identity(bundle):
    return {k: bundle.get(k) for k in ("model_id", "model_content_hash", "checkpoint_content_hash",
                                       "run_id", "generation_label", "training_regime")}


def run(root: Path, evaluation_id: str, candidate_ref: str, opponent_ref: str,
        seed: int, openings_count: int = 100, simulations: int = 100, cap: int = 1200,
        namespace: str = "diagnostic-overnight-g2", opponent_simulations: int | None = None):
    store = ExperimentStore(root)
    candidate = store.load_checkpoint(candidate_ref)
    opponent = store.load_checkpoint(opponent_ref)
    # Diagnostic checkpoints intentionally live outside the official model
    # namespace. Preserve an explicit checkpoint path for the Rust opponent
    # instead of resolving its model_id back through store.models.
    explicit_opponent = Path(opponent_ref)
    opponent_path = explicit_opponent if explicit_opponent.exists() else store.model_path(opponent["model_id"])
    directory = store.evaluations / namespace / evaluation_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path, result_path = directory / "openings.json", directory / "result.json"
    if not manifest_path.exists():
        random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed)
        openings = _generate_distinct_random_openings(openings_count, 8)
        atomic_json_write(manifest_path, {"schema_version": 2, "evaluation_id": evaluation_id,
          "diagnostic_only": True, "promotion_eligible": False, "official_lineage": False,
          "declared_before_execution": True,
          "candidate": identity(candidate), "opponent": identity(opponent), "opening_seed": seed,
          "num_openings": openings_count, "evaluation_max_moves": cap,
          "evaluation_semantics": EVALUATION_SEMANTICS_VERSION,
          "game_termination_semantics": GAME_TERMINATION_SEMANTICS, "num_simulations": simulations,
          "opponent_num_simulations": opponent_simulations,
          "root_noise": False, "temperature": 0, "eval_backend": "rust", "eval_batch_size": 64,
          "openings": openings})
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("opponent_num_simulations") != opponent_simulations or manifest["num_simulations"] != simulations:
        raise RuntimeError("declared manifest's simulation budget differs from this run's")
    if result_path.exists(): return json.loads(result_path.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ColourWarsNet().to(device); net.load_state_dict(candidate["model_state"]); net.eval()
    started = time.time()
    result = evaluate_vs_checkpoint_2p_paired(net, str(opponent_path), device,
      num_openings=openings_count, num_simulations=simulations, opening_plies=8, max_moves=cap,
      eval_backend="rust", eval_batch_size=64, openings=manifest["openings"], bootstrap_seed=seed,
      bootstrap_samples=10_000, confidence=.95, max_cap_rate=.35, practical_margin=0.0,
      candidate_identity=identity(candidate), opponent_identity=identity(opponent),
      raise_on_legacy_distinctness=False, opponent_num_simulations=opponent_simulations)
    result.update({"evaluation_id": evaluation_id, "diagnostic_only": True, "promotion_eligible": False,
                   "official_lineage": False,
                   "runtime_seconds": time.time() - started,
                   "opening_manifest": str(manifest_path.resolve())})
    atomic_json_write(result_path, result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--id",required=True)
    p.add_argument("--candidate",required=True);p.add_argument("--opponent",required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--openings",type=int,default=100)
    p.add_argument("--simulations",type=int,default=100);p.add_argument("--cap",type=int,default=1200)
    p.add_argument("--namespace",default="diagnostic-overnight-g2")
    p.add_argument("--opponent-simulations",type=int,default=None,
                   help="opponent's own MCTS budget (default: same as --simulations); 0 = raw policy")
    a=p.parse_args();r=run(a.root,a.id,a.candidate,a.opponent,a.seed,a.openings,a.simulations,a.cap,a.namespace,
                           a.opponent_simulations)
    print(json.dumps({"id":a.id,"wins":r["wins"],"draws":r["draws"],"losses":r["losses"],
                      "score":r["win_rate"],"gate":r["gate"],"runtime_seconds":r["runtime_seconds"]},indent=2))

if __name__ == "__main__": main()
