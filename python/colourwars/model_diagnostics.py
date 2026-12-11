"""Held-out whole-game and direct-network diagnostics; never trains or updates roles."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from colourwars.env import MAX_PLAYERS
from colourwars.experiment import ExperimentStore, atomic_json_write, atomic_torch_write
from colourwars.network import ColourWarsNet
from colourwars.rust_selfplay import generate_selfplay_games_rust


def _n_players(state):
    return int(np.argmax(state[MAX_PLAYERS + 2:MAX_PLAYERS + 5, 0, 0])) + 2


def generate_corpus(root: Path, out: Path, refs: list[str], games: int, seed: int, player_counts=(2,3,4)):
    if out.exists(): raise FileExistsError(out)
    store=ExperimentStore(root);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sources=[]
    for offset,ref in enumerate(refs):
        bundle=store.load_checkpoint(ref);net=ColourWarsNet().to(device);net.load_state_dict(bundle["model_state"])
        started=time.time(); generated=generate_selfplay_games_rust(net,device,games,100,64,player_counts=player_counts,max_moves=1200,seed=seed+offset)
        sources.append({"model_id":bundle["model_id"],"generation_label":bundle.get("generation_label"),
                        "model_content_hash":bundle["model_content_hash"],"seed":seed+offset,
                        "runtime_seconds":time.time()-started,"games":generated})
    atomic_torch_write(out,{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,
                            "official_lineage":False,"used_for_training":False,"player_counts":list(player_counts),
                            "created_at":time.time(),"sources":sources})
    return out


def analyse(root: Path, corpus_path: Path, refs: list[str], out: Path):
    corpus=torch.load(corpus_path,map_location="cpu",weights_only=False); rows=[]
    for src in corpus["sources"]:
        for gi,game in enumerate(src["games"]):
            capped=len(game)==1200 and not np.any(game[-1].value == 1)
            for ply,ex in enumerate(game): rows.append((src["generation_label"],gi,ply,len(game),capped,ex))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    states=np.stack([r[5].state for r in rows]); targets=np.stack([r[5].policy for r in rows]);values=np.stack([r[5].value for r in rows])
    nplayers=np.array([_n_players(r[5].state) for r in rows]); legal=((states[:,MAX_PLAYERS] == 0) | (states[:,0] > 0)).reshape(len(rows), -1)
    models={};predictions={}
    for ref in refs:
        b=ExperimentStore(root).load_checkpoint(ref);net=ColourWarsNet().to(device);net.load_state_dict(b["model_state"]);net.eval()
        ps=[];vs=[]
        with torch.no_grad():
            for start in range(0,len(rows),2048):
                logits,v=net(torch.from_numpy(states[start:start+2048]).to(device));ps.append(torch.softmax(logits,1).cpu().numpy());vs.append(v.cpu().numpy())
        predictions[b.get("generation_label") or f"I{b.get('legacy_source',{}).get('legacy_iteration','?')}"]=(np.concatenate(ps),np.concatenate(vs))
        models[b.get("generation_label") or f"I{b.get('legacy_source',{}).get('legacy_iteration','?')}"]={"model_id":b["model_id"],"model_hash":b["model_content_hash"]}
    def metrics(indices,predp,predv):
        p=np.clip(predp[indices],1e-9,1);t=targets[indices]; v=predv[indices];y=values[indices]; ns=nplayers[indices]
        mask=np.arange(MAX_PLAYERS)[None,:] < ns[:,None]; vv=v[mask];yy=y[mask]
        bins=np.linspace(-1,1,11); cal=[]
        for lo,hi in zip(bins[:-1],bins[1:]):
            bm=(vv>=lo)&((vv<hi) if hi<1 else (vv<=hi))
            if bm.any(): cal.append({"count":int(bm.sum()),"predicted_mean":float(vv[bm].mean()),"target_mean":float(yy[bm].mean())})
        return {"positions":len(indices),"policy_cross_entropy":float(-(t*np.log(p)).sum(1).mean()),
          "policy_target_entropy":float(-(np.clip(t,1e-9,1)*np.log(np.clip(t,1e-9,1))).sum(1).mean()),
          "predicted_policy_entropy":float(-(p*np.log(p)).sum(1).mean()),
          "top_action_agreement":float((p.argmax(1)==t.argmax(1)).mean()),
          "illegal_probability_mass":float((p*(~legal[indices])).sum(1).mean()),
          "value_mse":float(np.mean((vv-yy)**2)),"value_mae":float(np.mean(np.abs(vv-yy))),
          "value_bias":float(np.mean(vv-yy)),"value_correlation":float(np.corrcoef(vv,yy)[0,1]),
          "value_sign_accuracy":float(np.mean(np.sign(vv)==np.sign(yy))),"value_calibration_bins":cal,
          "value_calibration_abs_gap":float(sum(x["count"]*abs(x["predicted_mean"]-x["target_mean"]) for x in cal)/len(vv))}
    report={"schema_version":1,"diagnostic_only":True,"corpus":str(corpus_path.resolve()),"models":models,"model_metrics":{},"g1_g2":{}}
    groups={"all":np.arange(len(rows))}
    for n in (2,3,4): groups[f"{n}p"]=np.where(nplayers==n)[0]
    for source in sorted(set(r[0] for r in rows)):
        groups[f"source_{source}"]=np.array([i for i,r in enumerate(rows) if r[0]==source])
        for n in (2,3,4): groups[f"source_{source}_{n}p"]=np.array([i for i,r in enumerate(rows) if r[0]==source and nplayers[i]==n])
    for stage,(lo,hi) in {"early":(0,.25),"middle":(.25,.75),"late":(.75,1.01)}.items(): groups[stage]=np.array([i for i,r in enumerate(rows) if lo <= r[2]/r[3] < hi])
    groups["capped_source_games"]=np.array([i for i,r in enumerate(rows) if r[4]]);groups["natural_source_games"]=np.array([i for i,r in enumerate(rows) if not r[4]])
    groups["decisive_source_games"]=groups["natural_source_games"]
    groups["source_games_le300"]=np.array([i for i,r in enumerate(rows) if r[3]<=300]);groups["source_games_gt300"]=np.array([i for i,r in enumerate(rows) if r[3]>300])
    for label,(p,v) in predictions.items(): report["model_metrics"][label]={k:metrics(idx,p,v) for k,idx in groups.items() if len(idx)}
    p1,v1=predictions["G1"];p2,v2=predictions["G2"];a=np.clip(p1,1e-9,1);b=np.clip(p2,1e-9,1);m=(a+b)/2
    report["g1_g2"]={"positions":len(rows),"top1_agreement":float((a.argmax(1)==b.argmax(1)).mean()),
      "top3_overlap":float(np.mean([len(set(np.argpartition(x,-3)[-3:])&set(np.argpartition(y,-3)[-3:]))/3 for x,y in zip(a,b)])),
      "kl_g1_g2":float(np.mean(np.sum(a*np.log(a/b),1))),"kl_g2_g1":float(np.mean(np.sum(b*np.log(b/a),1))),
      "jensen_shannon":float(np.mean(.5*np.sum(a*np.log(a/m),1)+.5*np.sum(b*np.log(b/m),1))),
      "value_abs_difference":float(np.mean(np.abs(v1-v2))),"value_sign_flip_rate":float(np.mean(np.sign(v1)!=np.sign(v2)))}
    report["pairwise"]={}
    labels=list(predictions)
    for i,left in enumerate(labels):
        for right in labels[i+1:]:
            lp,lv=predictions[left];rp,rv=predictions[right];aa=np.clip(lp,1e-9,1);bb=np.clip(rp,1e-9,1);mm=(aa+bb)/2
            report["pairwise"][f"{left}__{right}"]={"positions":len(rows),"top1_agreement":float((aa.argmax(1)==bb.argmax(1)).mean()),
              "kl_left_right":float(np.mean(np.sum(aa*np.log(aa/bb),1))),"kl_right_left":float(np.mean(np.sum(bb*np.log(bb/aa),1))),
              "jensen_shannon":float(np.mean(.5*np.sum(aa*np.log(aa/mm),1)+.5*np.sum(bb*np.log(bb/mm),1))),
              "value_abs_difference":float(np.mean(np.abs(lv-rv))),"value_sign_flip_rate":float(np.mean(np.sign(lv)!=np.sign(rv)))}
    atomic_json_write(out,report);return report


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate");g.add_argument("--root",type=Path,required=True);g.add_argument("--out",type=Path,required=True);g.add_argument("--refs",nargs="+",required=True);g.add_argument("--games",type=int,default=30);g.add_argument("--seed",type=int,required=True);g.add_argument("--player-counts",nargs="+",type=int,default=[2,3,4])
    a=sub.add_parser("analyse");a.add_argument("--root",type=Path,required=True);a.add_argument("--corpus",type=Path,required=True);a.add_argument("--refs",nargs="+",required=True);a.add_argument("--out",type=Path,required=True)
    x=p.parse_args()
    if x.command=="generate": print(generate_corpus(x.root,x.out,x.refs,x.games,x.seed,tuple(x.player_counts)))
    else: print(json.dumps(analyse(x.root,x.corpus,x.refs,x.out)["g1_g2"],indent=2))

if __name__=="__main__":main()
