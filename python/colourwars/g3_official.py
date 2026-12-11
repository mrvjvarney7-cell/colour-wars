"""Official G3: a restart-safe pure-2p branch from G1 (never from G2)."""
from __future__ import annotations

import argparse, hashlib, json, math, random, time, uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from colourwars.diagnostic_eval import identity
from colourwars.env import MAX_PLAYERS
from colourwars.evaluate import _generate_distinct_random_openings, evaluate_vs_checkpoint_2p_paired
from colourwars.experiment import (ExperimentStore, atomic_json_write, atomic_torch_write,
    capture_rng_state, checkpoint_content_hash, load_into_training, make_checkpoint_bundle, restore_rng_state)
from colourwars.gseries import canonical_json_hash
from colourwars.network import ColourWarsNet
from colourwars.regime import EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS
from colourwars.rust_selfplay import generate_selfplay_games_rust
from colourwars.train import ReplayDataset, lr_for_iteration, summarize_selfplay_games, train_epoch

RUN_ID="cap1200-v2-from-legacy-iter52"
REGIME="trustworthy-2p-only-cap1200-v3"
GAMES=12_000; CAP=1_200; SIMS=100; BATCH=64; EPOCHS=4

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

def nplayers(ex): return int(np.argmax(ex.state[MAX_PLAYERS+2:MAX_PLAYERS+5,0,0]))+2

def paths(root: Path):
    store=ExperimentStore(root); run=store.runs/RUN_ID
    return store,run,run/"regime-trustworthy-2p-only-cap1200-v3.json"

def verify_state(root: Path, allow_active=False):
    store,run,boundary=paths(root)
    roles={r:store.load_checkpoint(r) for r in ("learner_latest","evaluation_champion","production")}
    state=store.load_run_state(RUN_ID)
    errors=[]
    champion_labels={"G1","G3"} if allow_active else {"G1"}
    if roles["evaluation_champion"].get("generation_label") not in champion_labels: errors.append("evaluation_champion is not G1/G3 as permitted")
    if roles["learner_latest"].get("generation_label") not in ({"G2","G3"} if allow_active else {"G2"}): errors.append("learner_latest is not G2")
    if roles["production"]["model_id"]!="legacy-iter36-champion-cap300": errors.append("production is not I36")
    if not state or state.get("next_generation_number")!=3: errors.append("next generation is not G3")
    if not allow_active and state and state.get("active_attempt") is not None: errors.append("official attempt already active")
    g1=store.load_checkpoint("m-5890646ac9cb44fba83042143f536e8b") if allow_active else roles["evaluation_champion"]
    store.verify_parent(g1)
    if not g1.get("optimizer_state",{}).get("state"): errors.append("G1 Adam state absent")
    if not allow_active and store.model_path("G3").exists(): errors.append("G3 checkpoint exists")
    if errors: raise RuntimeError("; ".join(errors))
    return store,state,roles

def preflight(root: Path):
    store,state,roles=verify_state(root)
    _,run,boundary=paths(root)
    if boundary.exists(): raise FileExistsError(boundary)
    if (store.selfplay/RUN_ID/"attempt-3-g3.pt").exists(): raise FileExistsError("G3 replay exists")
    old=json.loads(Path(state["branch_config"]).read_text())
    g1=roles["evaluation_champion"]
    value={"schema_version":1,"event":"official_training_regime_boundary","created_at":time.time(),
      "old_regime":state["active_run_regime"],"new_regime":REGIME,
      "reason":"G2 regressed; a fresh 6000-game pure-2p child of G1 beat G1 and G2",
      "immutable_history_unchanged":True,"official_lineage":True,"generation_number":3,"generation_label":"G3",
      "parent":{"generation_label":"G1","model_id":g1["model_id"],"model_content_hash":g1["model_content_hash"],"checkpoint_content_hash":g1["checkpoint_content_hash"]},
      "two_player_only":True,"selfplay_target_games":GAMES,"replay_policy":"new G3 games only",
      "authoritative_config":{"players":[2],"games":GAMES,"simulations":SIMS,"batch_size":BATCH,"cap":CAP,
        "backend":"rust","epochs":EPOCHS,"training_batch_size":BATCH,"symmetry_augmentation":"random-on-access D4",
        "replay_capacity_games":GAMES,"historical_replay":False,"architecture":"unchanged","optimizer":"Adam continuity from G1"},
      "schedule":{"schedule_iteration":state["next_schedule_iteration"],"base_learning_rate":old["authoritative_config"]["base_learning_rate"],
        "decay_origin":old["authoritative_config"]["lr_decay_origin"],"decay_every":old["authoritative_config"]["lr_decay_every"],"decay_gamma":old["authoritative_config"]["lr_decay_gamma"]}}
    value["configuration_hash"]=canonical_json_hash(value); atomic_json_write(boundary,value)
    return value

def reserve(root: Path):
    store,state,roles=verify_state(root)
    boundary=paths(root)[2]
    if not boundary.exists(): raise RuntimeError("regime boundary missing")
    attempt=store.reserve_attempt(RUN_ID)
    if attempt!=3: raise RuntimeError(f"expected attempt 3, got {attempt}")
    g1=roles["evaluation_champion"]
    active={"attempt_id":attempt,"stage":"reserved","started_at":time.time(),"generation_number":3,"generation_label":"G3",
      "parent_generation_label":"G1","parent_model_id":g1["model_id"],"parent_model_content_hash":g1["model_content_hash"],
      "parent_checkpoint_content_hash":g1["checkpoint_content_hash"],"schedule_iteration":state["next_schedule_iteration"],
      "regime_identifier":REGIME,"two_player_only":True,"selfplay_target_games":GAMES,"regime_boundary":str(boundary.resolve())}
    store.set_attempt_stage(RUN_ID,active); return active

def generate(root: Path, seed=103001):
    store,state,roles=verify_state(root,True); active=state["active_attempt"]
    segment=store.selfplay/RUN_ID/f"attempt-{active['attempt_id']}-g3.pt"
    if active["stage"]!="reserved": return torch.load(segment,map_location="cpu",weights_only=False)["selfplay_summary"]
    g1=store.load_checkpoint(active["parent_model_id"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=ColourWarsNet().to(device); net.load_state_dict(g1["model_state"]); net.eval()
    random.seed(seed);np.random.seed(seed%2**32);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    before=capture_rng_state(); started=time.time()
    games=generate_selfplay_games_rust(net,device,GAMES,SIMS,BATCH,player_counts=(2,),max_moves=CAP,seed=seed)
    runtime=time.time()-started
    if len(games)!=GAMES: raise RuntimeError(f"expected {GAMES} complete games, got {len(games)}")
    counts={2:0,3:0,4:0}
    for game in games:
        for ex in game: counts[nplayers(ex)]+=1
    if counts[3] or counts[4]: raise RuntimeError(f"impure replay: {counts}")
    summary=summarize_selfplay_games(games,CAP); lengths=np.array([len(g) for g in games]); order=np.sort(lengths)[::-1]
    summary.update({"schema_version":2,"official_lineage":True,"two_player_only":True,"player_count_positions":{str(k):v for k,v in counts.items()},
      "source_model_id":g1["model_id"],"generation_seed":seed,"runtime_seconds":runtime,"games_per_hour":GAMES/runtime*3600,
      "positions_per_hour":int(lengths.sum())/runtime*3600,"nominal_mcts_simulations":int(lengths.sum())*SIMS,
      "length_bands":{"le_300":int(lengths[lengths<=300].sum()),"301_600":int(lengths[(lengths>300)&(lengths<=600)].sum()),
        "601_900":int(lengths[(lengths>600)&(lengths<=900)].sum()),"901_1200":int(lengths[lengths>900].sum())},
      "position_weighting":{"longest_1pct_position_share":int(order[:math.ceil(GAMES*.01)].sum())/int(lengths.sum()),
        "longest_5pct_position_share":int(order[:math.ceil(GAMES*.05)].sum())/int(lengths.sum()),
        "longest_10pct_position_share":int(order[:math.ceil(GAMES*.10)].sum())/int(lengths.sum()),
        "capped_game_position_share":int(lengths[lengths==CAP].sum())/int(lengths.sum())}})
    atomic_torch_write(segment,{"schema_version":2,"run_id":RUN_ID,"attempt_id":active["attempt_id"],"source_model_id":g1["model_id"],
      "source_model_content_hash":g1["model_content_hash"],"two_player_only":True,"games":games,"rng_before":before,"rng_after":capture_rng_state(),"selfplay_summary":summary})
    summary["storage_bytes"]=segment.stat().st_size;summary["segment_sha256"]=sha256_file(segment)
    atomic_json_write(store.runs/RUN_ID/"events"/f"attempt-{active['attempt_id']}-g3-selfplay.json",summary)
    active.update(stage="selfplay_saved",selfplay_segment=str(segment.resolve()),selfplay_summary=summary);store.set_attempt_stage(RUN_ID,active)
    return summary

def train(root: Path, seed=103002):
    store,state,roles=verify_state(root,True);active=state["active_attempt"]
    if active["stage"] not in ("selfplay_saved","training"): return store.load_checkpoint(active["candidate_model_id"])
    seg=torch.load(active["selfplay_segment"],map_location="cpu",weights_only=False);games=seg["games"]
    if len(games)!=GAMES or any(nplayers(ex)!=2 for g in games for ex in g): raise RuntimeError("G3 replay purity/count failure")
    parent=store.load_checkpoint(active["parent_model_id"]);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=ColourWarsNet().to(device);opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=1e-4);load_into_training(parent,net,opt)
    start_steps=sorted({int(v["step"].item() if torch.is_tensor(v["step"]) else v["step"]) for v in opt.state.values() if "step" in v})
    lr=lr_for_iteration(.001,active["schedule_iteration"],41,10,.7)
    for pg in opt.param_groups:pg["lr"]=lr
    random.seed(seed);np.random.seed(seed%2**32);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    active["stage"]="training";store.set_attempt_stage(RUN_ID,active)
    flat=[ex for g in games for ex in g];loader=DataLoader(ReplayDataset(flat,symmetry_augment=True),batch_size=BATCH,shuffle=True)
    metrics=[];started=time.time()
    for ep in range(EPOCHS):
        t=time.time();m=train_epoch(net,loader,opt,device);m.update(epoch=ep+1,runtime_seconds=time.time()-t,learning_rate=lr,optimizer_updates=m["batches"]);metrics.append(m);print(json.dumps(m),flush=True)
    end_steps=sorted({int(v["step"].item() if torch.is_tensor(v["step"]) else v["step"]) for v in opt.state.values() if "step" in v})
    replay=[{"source_model_id":parent["model_id"],"attempt_id":active["attempt_id"],"segment":active["selfplay_segment"],"game_index":i,"num_players":2,"examples":g} for i,g in enumerate(games)]
    training={"epochs":metrics,"training_runtime_sec":time.time()-started,"example_presentations":len(flat)*EPOCHS,
      "optimizer_updates":sum(x["batches"] for x in metrics),"starting_adam_steps":start_steps,"ending_adam_steps":end_steps,"nan_inf":False}
    bundle=make_checkpoint_bundle(net=net,optimizer=opt,run_id=RUN_ID,attempt_id=active["attempt_id"],learner_generation=3,parent=parent,
      training_config={"epochs":EPOCHS,"batch_size":BATCH,"symmetry_augment":True,"optimizer":"Adam","optimizer_continuity":"exact G1 state",
        "lr":lr,"schedule_iteration":active["schedule_iteration"],"seed":seed,"two_player_only":True},
      selfplay_config={"games_per_iter":GAMES,"two_player_only":True,"player_counts":[2],"simulations":SIMS,"selfplay_batch_size":BATCH,
        "selfplay_backend":"rust","selfplay_max_moves":CAP,"seed":seg.get("generation_seed",103001),"training_regime":REGIME},
      evaluation_config={"player_count":2,"simulations":SIMS,"cap":CAP,"gate":"paired-bootstrap-v1"},replay=replay,
      replay_metadata={"schema_version":2,"game_count":GAMES,"position_count":len(flat),"capacity_games":GAMES,"two_player_only":True,
        "player_count_positions":{"2":len(flat),"3":0,"4":0},"segments":[active["selfplay_segment"]],"segment_sha256":active["selfplay_summary"]["segment_sha256"]},
      repo_root=Path(__file__).resolve().parents[2],model_id="G3",training_metrics=training,training_regime=REGIME,active_run_regime=REGIME,
      generation_number=3,generation_label="G3",parent_generation_label="G1",naming_series="G",schedule_iteration=active["schedule_iteration"])
    bundle.update(official_lineage=True,two_player_only=True,regime_identifier=REGIME,selfplay_games=GAMES,cap=CAP)
    bundle["checkpoint_content_hash"]=checkpoint_content_hash(bundle);store.save_checkpoint(bundle);store.update_alias("learner_latest",bundle)
    active.update(stage="candidate_saved",candidate_model_id="G3",candidate_path=str(store.model_path("G3")),stats=training);store.set_attempt_stage(RUN_ID,active)
    return bundle

def evaluate(root: Path, replication=False, seed=None):
    store,state,roles=verify_state(root,True);active=state["active_attempt"];candidate=store.load_checkpoint("G3");champ=store.load_checkpoint(active["parent_model_id"])
    suffix="replication" if replication else "promotion"; seed=seed or (103004 if replication else 103003)
    directory=store.evaluations/RUN_ID/f"attempt-{active['attempt_id']}-g3-{suffix}";directory.mkdir(parents=True,exist_ok=True)
    mp=directory/"openings.json";rp=directory/"result.json"
    if not mp.exists():
        random.seed(seed);np.random.seed(seed%2**32);torch.manual_seed(seed); openings=_generate_distinct_random_openings(100,8)
        atomic_json_write(mp,{"schema_version":2,"evaluation_id":f"g3-{suffix}-{uuid.uuid4().hex}","promotion_eligible":not replication,
          "independent_replication":replication,"declared_before_execution":True,"seed":seed,"candidate":identity(candidate),"opponent":identity(champ),
          "num_openings":100,"simulations":SIMS,"cap":CAP,"root_noise":False,"temperature":0,"backend":"rust","openings":openings})
    manifest=json.loads(mp.read_text())
    if rp.exists():result=json.loads(rp.read_text())
    else:
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu");net=ColourWarsNet().to(device);net.load_state_dict(candidate["model_state"]);net.eval();started=time.time()
        result=evaluate_vs_checkpoint_2p_paired(net,str(store.model_path(champ["model_id"])),device,num_openings=100,num_simulations=SIMS,
          opening_plies=8,max_moves=CAP,eval_backend="rust",eval_batch_size=BATCH,openings=manifest["openings"],bootstrap_seed=seed,
          bootstrap_samples=10_000,confidence=.95,max_cap_rate=.35,practical_margin=0,candidate_identity=identity(candidate),opponent_identity=identity(champ),raise_on_legacy_distinctness=False)
        result.update(evaluation_id=manifest["evaluation_id"],runtime_seconds=time.time()-started,opening_manifest=str(mp.resolve()),independent_replication=replication)
        atomic_json_write(rp,result)
    if not replication:
        if result["gate"]["promoted"]:store.update_alias("evaluation_champion",candidate)
        active.update(stage="promotion_evaluation_saved",promotion_result=str(rp.resolve()),canonical_promoted=bool(result["gate"]["promoted"]));store.set_attempt_stage(RUN_ID,active)
    else:
        active.update(stage="replication_saved",replication_result=str(rp.resolve()));store.set_attempt_stage(RUN_ID,active)
    return result

def complete(root: Path):
    store,state,_=verify_state(root,True);active=state["active_attempt"]
    if active["stage"]!="replication_saved":raise RuntimeError("replication not complete")
    state["active_attempt"]=None;state["next_generation_number"]=4;state["next_schedule_iteration"]=56;state["active_run_regime"]=REGIME;store.save_run_state(state)
    return state

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["preflight","reserve","generate","train","evaluate1","evaluate2","complete"]);p.add_argument("--root",type=Path,required=True);a=p.parse_args()
    fn={"preflight":preflight,"reserve":reserve,"generate":generate,"train":train,"evaluate1":lambda r:evaluate(r,False),"evaluate2":lambda r:evaluate(r,True),"complete":complete}[a.command]
    print(json.dumps(fn(a.root),default=str,indent=2))

if __name__=="__main__":main()
