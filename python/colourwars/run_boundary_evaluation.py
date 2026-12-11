"""Promotion-eligible initial cap-1200 evaluation; no training or deployment."""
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
from colourwars.regime import (
    EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS, HARD_MOVE_CAP_DEFAULT,
)

EVALUATION_ID = "eval-cap1200-v2-iter52-vs-iter36-initial"
OPENING_SEED = 1_200_523_600


def identity(bundle):
    return {k: bundle[k] for k in ("model_id", "model_content_hash", "checkpoint_content_hash",
                                    "run_id", "learner_generation", "training_regime")}


def run(root: Path):
    store=ExperimentStore(root);candidate=store.load_checkpoint("learner_latest");champion=store.load_checkpoint("evaluation_champion")
    if candidate["model_id"] != "legacy-iter52-cap300" or champion["model_id"] != "legacy-iter36-champion-cap300":
        raise RuntimeError("initial boundary evaluation requires the pre-registered legacy iter52/iter36 roles")
    directory=store.evaluations/candidate["run_id"]/EVALUATION_ID;directory.mkdir(parents=True,exist_ok=True)
    manifest_path=directory/"openings.json";result_path=directory/"result.json";decision_path=directory/"decision.json"
    if not manifest_path.exists():
        random.seed(OPENING_SEED);np.random.seed(OPENING_SEED % (2**32));torch.manual_seed(OPENING_SEED)
        openings=_generate_distinct_random_openings(100,8)
        atomic_json_write(manifest_path,{"schema_version":2,"evaluation_id":EVALUATION_ID,
          "promotion_eligible":True,"declared_before_execution":True,"candidate":identity(candidate),
          "opponent":identity(champion),"opening_seed":OPENING_SEED,"num_openings":100,
          "evaluation_max_moves":HARD_MOVE_CAP_DEFAULT,"evaluation_semantics":EVALUATION_SEMANTICS_VERSION,
          "game_termination_semantics":GAME_TERMINATION_SEMANTICS,"num_simulations":100,
          "root_noise":False,"temperature":0,"eval_backend":"rust","eval_batch_size":64,"openings":openings})
    manifest=json.loads(manifest_path.read_text())
    if result_path.exists(): result=json.loads(result_path.read_text())
    else:
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu");net=ColourWarsNet().to(device)
        net.load_state_dict(candidate["model_state"]);net.eval();started=time.time()
        result=evaluate_vs_checkpoint_2p_paired(net,str(store.model_path(champion["model_id"])),device,
          num_openings=100,num_simulations=100,opening_plies=8,max_moves=HARD_MOVE_CAP_DEFAULT,
          eval_backend="rust",eval_batch_size=64,openings=manifest["openings"],bootstrap_seed=OPENING_SEED,
          bootstrap_samples=10_000,confidence=.95,max_cap_rate=.35,practical_margin=0.0,
          candidate_identity=identity(candidate),opponent_identity=identity(champion),raise_on_legacy_distinctness=False)
        result.update({"evaluation_id":EVALUATION_ID,"promotion_eligible":True,
                       "declared_promotion_eligible_before_execution":True,"runtime_seconds":time.time()-started,
                       "opening_manifest":str(manifest_path.resolve())})
        atomic_json_write(result_path,result)
    if not decision_path.exists():
        promoted=bool(result["gate"]["promoted"])
        before=champion["model_id"]
        if promoted: store.update_alias("evaluation_champion",candidate)
        production=store.load_checkpoint("production")
        decision={"schema_version":1,"evaluation_id":EVALUATION_ID,"promotion_eligible":True,
                  "gate_status":result["gate"]["status"],"promoted":promoted,
                  "champion_before":before,"champion_after":candidate["model_id"] if promoted else before,
                  "learner_latest":candidate["model_id"],"production":production["model_id"],
                  "production_changed":False,"decided_at":time.time()}
        atomic_json_write(decision_path,decision)
    return result,json.loads(decision_path.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);a=p.parse_args()
    result,decision=run(a.root);print(json.dumps({"gate":result["gate"],"wins":result["wins"],
      "draws":result["draws"],"losses":result["losses"],"decision":decision},indent=2))
if __name__=="__main__":main()
