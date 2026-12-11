from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
import sys
from colourwars.selfplay import TrainingExample

from colourwars.experiment import (
    ExperimentStore, capture_rng_state, load_into_training, load_legacy_weights,
    make_checkpoint_bundle, model_content_hash, restore_rng_state, atomic_torch_write,
)


def net_and_opt():
    net = torch.nn.Linear(2, 1)
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    return net, opt


def bundle(tmp_path, net=None, opt=None, parent=None, generation=0, attempt=0, replay=None, run="r1"):
    net, opt = (net, opt) if net is not None else net_and_opt()
    return make_checkpoint_bundle(
        net=net, optimizer=opt, run_id=run, attempt_id=attempt, learner_generation=generation,
        parent=parent, training_config={"lr": .01}, selfplay_config={"seed": 4},
        replay=[] if replay is None else replay,
        replay_metadata={"schema_version": 1, "game_count": len(replay or []), "segments": []},
        repo_root=Path(tmp_path),
    )


def step(net, opt, x=torch.tensor([[1., 2.]]), y=torch.tensor([[.5]])):
    opt.zero_grad(); loss=((net(x)-y)**2).mean(); loss.backward(); opt.step()


def test_checkpoint_bundle_round_trip_parent_hash_optimizer_replay_and_alias(tmp_path):
    store=ExperimentStore(tmp_path); net,opt=net_and_opt(); step(net,opt)
    segment=tmp_path/"segment.pt"
    atomic_torch_write(segment,{"source_model_id":"source","attempt_id":1,"games":[["whole-game"]]})
    replay=[{"source_model_id":"source","attempt_id":1,"segment":str(segment),
             "game_index":0,"examples":["whole-game"]}]
    b=bundle(tmp_path,net,opt,replay=replay); path=store.save_checkpoint(b)
    got=store.load_checkpoint(b["model_id"])
    assert path.exists() and got["model_content_hash"]==model_content_hash(got["model_state"])
    assert got["optimizer_state"]["state"] and "examples" not in got["replay"][0]
    assert store.materialize_replay(got)[0]["examples"]==["whole-game"]
    store.update_alias("learner_latest",got)
    assert store.resolve_alias("learner_latest")==path
    child=bundle(tmp_path,net,opt,parent=got,generation=1,attempt=1)
    assert child["parent_model_id"]==got["model_id"]
    assert child["parent_model_content_hash"]==got["model_content_hash"]
    store.save_checkpoint(child)
    assert store.verify_parent(child)


def test_immutable_collision_and_bad_parent_hash_detection(tmp_path):
    store=ExperimentStore(tmp_path); b=bundle(tmp_path); store.save_checkpoint(b)
    with pytest.raises(FileExistsError): store.save_checkpoint(b)
    bad=dict(b); bad["model_id"]="bad"; bad["model_content_hash"]="0"*64
    with pytest.raises(ValueError): store.save_checkpoint(bad)


def test_alias_never_changes_when_target_is_invalid(tmp_path):
    store=ExperimentStore(tmp_path); b=bundle(tmp_path); store.save_checkpoint(b); store.update_alias("learner_latest",b)
    before=(store.aliases/"learner_latest.json").read_bytes()
    broken=dict(b); broken["model_id"]="missing"
    with pytest.raises(FileNotFoundError): store.update_alias("learner_latest",broken)
    assert (store.aliases/"learner_latest.json").read_bytes()==before


def test_explicit_resume_from_champion_resolves_champion_not_learner(tmp_path):
    store=ExperimentStore(tmp_path); net,opt=net_and_opt(); champion=bundle(tmp_path,net,opt)
    store.save_checkpoint(champion); store.update_alias("evaluation_champion",champion)
    step(net,opt); learner=bundle(tmp_path,net,opt,parent=champion,generation=1,attempt=1)
    store.save_checkpoint(learner); store.update_alias("learner_latest",learner)
    assert store.load_checkpoint("evaluation_champion")["model_id"]==champion["model_id"]
    assert store.load_checkpoint("learner_latest")["model_id"]==learner["model_id"]


def test_optimizer_and_rng_restore(tmp_path):
    random.seed(9); np.random.seed(9); torch.manual_seed(9)
    net,opt=net_and_opt(); step(net,opt); b=bundle(tmp_path,net,opt)
    expected=(random.random(),np.random.random(),torch.rand(1).item())
    net2,opt2=net_and_opt(); load_into_training(b,net2,opt2)
    actual=(random.random(),np.random.random(),torch.rand(1).item())
    assert actual==expected
    assert opt2.state_dict()["state"].keys()==opt.state_dict()["state"].keys()


def test_attempt_ids_monotonic_and_active_attempt_not_reused(tmp_path):
    store=ExperimentStore(tmp_path); store.save_run_state({"run_id":"r","next_attempt_id":1,"active_attempt":None})
    assert store.reserve_attempt("r")==1
    store.set_attempt_stage("r",None)
    assert store.reserve_attempt("r")==2


def _lineage(tmp_path, restart):
    torch.manual_seed(22); store=ExperimentStore(tmp_path); A_net,A_opt=net_and_opt()
    A=bundle(tmp_path,A_net,A_opt); store.save_checkpoint(A)
    for role in ("learner_latest","evaluation_champion","production"): store.update_alias(role,A)
    step(A_net,A_opt); B=bundle(tmp_path,A_net,A_opt,parent=A,generation=1,attempt=1,replay=[{"attempt_id":1,"examples":[1]}])
    store.save_checkpoint(B); store.update_alias("learner_latest",B)  # failed promotion: champion remains A
    if restart:
        A_net,A_opt=net_and_opt(); B=store.load_checkpoint("learner_latest"); load_into_training(B,A_net,A_opt)
    step(A_net,A_opt); C=bundle(tmp_path,A_net,A_opt,parent=B,generation=2,attempt=2,replay=B["replay"])
    return C, store.load_checkpoint("evaluation_champion")


def test_failed_promotion_restart_continues_from_latest_learner(tmp_path):
    uninterrupted, champ1=_lineage(tmp_path/"u",False)
    resumed, champ2=_lineage(tmp_path/"r",True)
    assert uninterrupted["parent_model_content_hash"]==resumed["parent_model_content_hash"]
    assert uninterrupted["model_content_hash"]==resumed["model_content_hash"]
    assert champ1["learner_generation"]==champ2["learner_generation"]==0


def test_candidate_saved_journal_supports_evaluation_without_retraining(tmp_path):
    store=ExperimentStore(tmp_path); b=bundle(tmp_path); store.save_checkpoint(b)
    store.save_run_state({"run_id":"r1","next_attempt_id":2,"active_attempt":{
        "attempt_id":1,"stage":"candidate_saved","candidate_model_id":b["model_id"]}})
    state=store.load_run_state("r1")["active_attempt"]
    assert state["stage"]=="candidate_saved"
    assert store.load_checkpoint(state["candidate_model_id"])["model_content_hash"]==b["model_content_hash"]


def test_legacy_checkpoint_loading_does_not_invent_parent(tmp_path):
    net,_=net_and_opt(); path=tmp_path/"old.pt"; torch.save(net.state_dict(),path)
    state,meta=load_legacy_weights(path)
    assert model_content_hash(state)==meta["model_content_hash"]
    assert meta["parent_lineage"]=="unknown"


def test_training_entrypoint_fresh_then_resume_resolves_learner_latest(tmp_path, monkeypatch):
    from colourwars import train
    root=tmp_path/"experiment"
    monkeypatch.setattr(sys,"argv",["train","--iterations","0","--experiment-root",str(root),
                                    "--run-id","entry-run","--selfplay-backend","python"])
    train.main()
    first=ExperimentStore(root).load_checkpoint("learner_latest")
    monkeypatch.setattr(sys,"argv",["train","--iterations","0","--experiment-root",str(root),"--resume"])
    train.main()
    assert ExperimentStore(root).load_checkpoint("learner_latest")["model_id"]==first["model_id"]


def test_real_training_loop_failed_promotion_restart_matches_uninterrupted(tmp_path, monkeypatch):
    from colourwars import train
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    example=TrainingExample(np.zeros((10,7,7),np.float32),np.full(49,1/49,np.float32),np.zeros(4,np.float32))
    monkeypatch.setattr(train,"generate_selfplay",lambda *a,**k:[[example]])
    monkeypatch.setattr(train,"_generate_distinct_random_openings",
                        lambda n,p:[{"opening_actions":[0,1],"canonical_key":[i]} for i in range(n)])
    gate={"gate_version":"paired-bootstrap-v1","status":"do_not_promote","promoted":False,
          "health_status":"healthy","confidence_interval":{"lower":.4,"upper":.6},"cap_rate":0.0}
    result={"win_rate":.5,"wins":0,"draws":2,"losses":0,"attempted":2,
            "distinct_opening_count":1,"distinct_at_mid20":0,"games_reaching_mid20":0,
            "distinct_final":2,"openings":[],"gate":gate}
    monkeypatch.setattr(train,"evaluate_vs_checkpoint_2p_paired",lambda *a,**k:result)
    monkeypatch.setattr(train,"evaluate_vs_random",lambda *a,**k:.5)
    monkeypatch.setattr(train,"TRAINING_LOG_PATH",str(tmp_path/"test-training.jsonl"))
    common=["--games-per-iter","1","--epochs","1","--batch-size","1","--replay-buffer-games","2",
            "--eval-openings","1","--eval-games","1","--selfplay-backend","python"]
    uninterrupted_root=tmp_path/"uninterrupted"
    monkeypatch.setattr(sys,"argv",["train","--iterations","2","--experiment-root",str(uninterrupted_root),
                                    "--run-id","u"]+common)
    train.main()
    uninterrupted=ExperimentStore(uninterrupted_root).load_checkpoint("learner_latest")
    resumed_root=tmp_path/"resumed"
    monkeypatch.setattr(sys,"argv",["train","--iterations","1","--experiment-root",str(resumed_root),
                                    "--run-id","r"]+common)
    train.main()
    B=ExperimentStore(resumed_root).load_checkpoint("learner_latest")
    assert ExperimentStore(resumed_root).load_checkpoint("evaluation_champion")["learner_generation"]==0
    monkeypatch.setattr(sys,"argv",["train","--iterations","1","--experiment-root",str(resumed_root),"--resume"])
    train.main()
    resumed=ExperimentStore(resumed_root).load_checkpoint("learner_latest")
    assert resumed["parent_model_id"]==B["model_id"]
    assert resumed["learner_generation"]==uninterrupted["learner_generation"]==2
    assert resumed["model_content_hash"]==uninterrupted["model_content_hash"]
