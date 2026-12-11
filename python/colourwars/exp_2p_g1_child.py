"""Pure two-player diagnostic branch from G1. Never touches official aliases/run state."""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from colourwars.env import MAX_PLAYERS
from colourwars.experiment import (ExperimentStore, atomic_json_write, atomic_torch_write,
    checkpoint_content_hash, load_into_training, make_checkpoint_bundle)
from colourwars.network import ColourWarsNet
from colourwars.rust_selfplay import generate_selfplay_games_rust
from colourwars.train import ReplayDataset, summarize_selfplay_games, train_epoch

LABEL="EXP-2P-G1-CHILD"
NS="diagnostic-exp-2p-g1-child"
SLUG="exp-2p-g1-child"
TARGET_GAMES=1500

def configure(label: str, slug: str, games: int):
    global LABEL,NS,SLUG,TARGET_GAMES
    LABEL=label;SLUG=slug;NS=f"diagnostic-{slug}";TARGET_GAMES=games

def nplayers(ex):
    return int(np.argmax(ex.state[MAX_PLAYERS+2:MAX_PLAYERS+5,0,0]))+2

def assert_pure_2p(games):
    bad=[]
    for gi,g in enumerate(games):
        for pi,e in enumerate(g):
            if nplayers(e)!=2: bad.append((gi,pi,nplayers(e)))
    if bad: raise ValueError(f"non-2p examples found: {bad[:10]}")

def paths(root):
    base=Path(root)/"diagnostics"/SLUG
    return base,base/"manifest.json",base/f"selfplay-{TARGET_GAMES}-2p.pt",base/f"{LABEL}.pt"

def preflight(root):
    store=ExperimentStore(root);base,manifest,segment,model=paths(root)
    if base.exists(): raise FileExistsError(f"isolated namespace already exists: {base}")
    aliases={r:store.load_checkpoint(r) for r in ("learner_latest","evaluation_champion","production")}
    state=store.load_run_state("cap1200-v2-from-legacy-iter52")
    g1=aliases["evaluation_champion"]
    if g1.get("generation_label")!="G1": raise ValueError("evaluation_champion is not G1")
    if aliases["learner_latest"].get("generation_label")!="G2": raise ValueError("learner_latest is not G2")
    if aliases["production"]["model_id"]!="legacy-iter36-champion-cap300": raise ValueError("production is not I36")
    if state.get("active_attempt") is not None: raise ValueError("official attempt is active")
    if state.get("next_generation_number")!=3: raise ValueError("unexpected official generation counter")
    if not g1.get("optimizer_state",{}).get("state"): raise ValueError("G1 optimizer state absent")
    base.mkdir(parents=True)
    config={"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,
      "label":LABEL,"parent":{"label":"G1","model_id":g1["model_id"],"model_content_hash":g1["model_content_hash"],"checkpoint_content_hash":g1["checkpoint_content_hash"]},
      "purpose":"compute_matched_pure_2p_test" if TARGET_GAMES==6000 else "pure_2p_test",
      "target_selfplay_games":TARGET_GAMES,
      "intended_workload":{"games":TARGET_GAMES,"player_counts":[2],"backend":"rust","simulations":100,"selfplay_batch_size":64,"cap":1200},
      "training":{"epochs":4,"batch_size":64,"symmetry_augmentation":True,"optimizer":"Adam","optimizer_state":"exact clone from G1","learning_rate":g1["lr_state"]["param_group_lrs"]},
      "evaluation":{"player_count":2,"paired_opening_clusters":100,"simulations":100,"backend":"rust","batch_size":64,"cap":1200,"root_noise":False,"temperature":0,"max_cap_rate":.35,"statistics":"paired-bootstrap-v1"},
      "constraints":{"training_supervision":"new selfplay segment only","historical_replay":False,"multiplayer":False,"aliases_mutable":False}}
    atomic_json_write(manifest,config)
    return config

def generate(root,seed=102001):
    store=ExperimentStore(root);base,manifest,segment,_=paths(root)
    if not manifest.exists(): raise ValueError("preflight manifest missing")
    if segment.exists(): raise FileExistsError(segment)
    g1=store.load_checkpoint("evaluation_champion")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=ColourWarsNet().to(device);net.load_state_dict(g1["model_state"])
    random.seed(seed);np.random.seed(seed%2**32);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    started=time.time()
    games=generate_selfplay_games_rust(net,device,TARGET_GAMES,100,64,player_counts=(2,),max_moves=1200,seed=seed)
    runtime=time.time()-started
    if len(games)!=TARGET_GAMES: raise ValueError(f"expected {TARGET_GAMES} games, got {len(games)}")
    assert_pure_2p(games)
    summary=summarize_selfplay_games(games,1200);lengths=np.array([len(g) for g in games]);order=np.sort(lengths)[::-1]
    capped_positions=sum(len(g) for g in games if len(g)==1200 and not np.any(g[-1].value[:2]==1))
    summary.update({"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,
      "two_player_only":True,"source_model_id":g1["model_id"],"generation_seed":seed,"runtime_seconds":runtime,
      "games_per_hour":TARGET_GAMES/runtime*3600,"positions_per_hour":int(lengths.sum())/runtime*3600,
      "storage_note":"one immutable segment; game identity is segment hash + game index; Rust backend exposes a batch seed, not per-game sub-seeds",
      "position_weighting":{"average_positions_per_game":float(lengths.mean()),"capped_game_position_share":capped_positions/int(lengths.sum()),
        "longest_1pct_position_share":int(order[:math.ceil(TARGET_GAMES*.01)].sum())/int(lengths.sum()),
        "longest_5pct_position_share":int(order[:math.ceil(TARGET_GAMES*.05)].sum())/int(lengths.sum()),
        "longest_10pct_position_share":int(order[:math.ceil(TARGET_GAMES*.10)].sum())/int(lengths.sum())}})
    bundle={"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,
      "two_player_only":True,"source_model_id":g1["model_id"],"source_model_content_hash":g1["model_content_hash"],
      "attempt_id":f"{LABEL}-SP","seed":seed,"games":games,"rng_after":torch.get_rng_state(),"selfplay_summary":summary}
    atomic_torch_write(segment,bundle);summary["storage_bytes"]=segment.stat().st_size
    atomic_json_write(base/"selfplay-summary.json",summary)
    return summary

def train(root,seed=102002):
    store=ExperimentStore(root);base,_,segment,out=paths(root)
    if out.exists(): raise FileExistsError(out)
    seg=torch.load(segment,map_location="cpu",weights_only=False);games=seg["games"]
    assert_pure_2p(games)
    if len(games)!=TARGET_GAMES: raise ValueError(f"replay is not exactly {TARGET_GAMES} games")
    parent=store.load_checkpoint("evaluation_champion")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=ColourWarsNet().to(device);opt=torch.optim.Adam(net.parameters(),lr=.0007,weight_decay=1e-4)
    load_into_training(parent,net,opt)
    random.seed(seed);np.random.seed(seed%2**32);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    flat=[e for g in games for e in g];loader=DataLoader(ReplayDataset(flat,symmetry_augment=True),batch_size=64,shuffle=True)
    metrics=[];started=time.time()
    for ep in range(4):
        t=time.time();m=train_epoch(net,loader,opt,device);m.update(epoch=ep+1,runtime_seconds=time.time()-t,learning_rate=opt.param_groups[0]["lr"]);metrics.append(m)
        print(json.dumps(m),flush=True)
    replay=[{"source_model_id":parent["model_id"],"attempt_id":f"{LABEL}-SP","segment":str(segment.resolve()),"game_index":i,"num_players":2,"examples":g} for i,g in enumerate(games)]
    bundle=make_checkpoint_bundle(net=net,optimizer=opt,run_id=NS,attempt_id=0,learner_generation=1,parent=parent,
      training_config={"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"two_player_only":True,"epochs":4,"batch_size":64,"symmetry_augment":True,"optimizer_state":"exact clone from G1","lr":opt.param_groups[0]["lr"],"seed":seed,"policy_loss":"unchanged","value_loss":"unchanged","loss_weighting":"unchanged"},
      selfplay_config={"new_selfplay":True,"two_player_only":True,"target_selfplay_games":TARGET_GAMES,"games":TARGET_GAMES,"simulations":100,"backend":"rust","batch_size":64,"cap":1200,"segment":str(segment.resolve())},
      replay=replay,replay_metadata={"game_count":TARGET_GAMES,"position_count":len(flat),"two_player_only":True,"player_count_positions":{"2":len(flat),"3":0,"4":0},"segments":[str(segment.resolve())]},
      repo_root=Path(__file__).resolve().parents[2],model_id=LABEL,training_metrics={"epochs":metrics,"runtime_seconds":time.time()-started},
      training_regime="diagnostic-pure-2p-not-official",active_run_regime="diagnostic-pure-2p-not-official",generation_label=LABEL,parent_generation_label="G1",naming_series="EXP",schedule_iteration=None,
      evaluation_config={"diagnostic_only":True,"promotion_eligible":False,"player_count":2,"simulations":100,"cap":1200,"paired_bootstrap":True})
    bundle["official_lineage"]=False;bundle["two_player_only"]=True
    bundle["checkpoint_content_hash"]=checkpoint_content_hash(bundle)
    atomic_torch_write(out,bundle)
    atomic_json_write(base/"training-summary.json",{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"model_id":LABEL,"model_content_hash":bundle["model_content_hash"],"checkpoint_content_hash":bundle["checkpoint_content_hash"],"parent_model_id":parent["model_id"],"epochs":metrics,"runtime_seconds":time.time()-started})
    return bundle

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["preflight","generate","train"]);p.add_argument("--root",type=Path,required=True);p.add_argument("--seed",type=int)
    p.add_argument("--label",default="EXP-2P-G1-CHILD");p.add_argument("--slug",default="exp-2p-g1-child");p.add_argument("--games",type=int,default=1500)
    a=p.parse_args();configure(a.label,a.slug,a.games)
    if a.command=="preflight": r=preflight(a.root)
    elif a.command=="generate": r=generate(a.root,a.seed or 102001)
    else: r=train(a.root,a.seed or 102002)
    print(json.dumps(r if a.command!="train" else {k:r[k] for k in ("model_id","model_content_hash","checkpoint_content_hash","parent_model_id")},default=str,indent=2))

if __name__=="__main__":main()
