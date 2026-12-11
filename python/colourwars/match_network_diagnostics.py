"""Compare raw networks on persisted G2-vs-G1 match trajectories."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch
from colourwars.env import ColourWarsEnv
from colourwars.experiment import ExperimentStore, atomic_json_write
from colourwars.network import ColourWarsNet
def run(root,results,refs,out,stride):
 rows=[]
 for rp in results:
  d=json.loads(rp.read_text())
  for op in d["openings"]:
   for game in op["games"]:
    env=ColourWarsEnv(2)
    for a in op["opening_actions"]:env=env.step(a)
    for ply,a in enumerate(game["search_moves"]):
     if ply%stride==0 and env.current_player==game["candidate_seat"]:
      rows.append((env.encode_state(),a,game["candidate_score"],len(env.legal_moves()),ply/max(1,len(game["search_moves"]))))
     env=env.step(a)
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu");states=np.stack([x[0] for x in rows]);pred={}
 for ref in refs:
  b=ExperimentStore(root).load_checkpoint(ref);net=ColourWarsNet().to(device);net.load_state_dict(b["model_state"]);net.eval();ps=[];vs=[]
  with torch.no_grad():
   for i in range(0,len(rows),2048):
    l,v=net(torch.from_numpy(states[i:i+2048]).to(device));ps.append(torch.softmax(l,1).cpu().numpy());vs.append(v[:,0].cpu().numpy())
  pred[b["generation_label"]]=(np.concatenate(ps),np.concatenate(vs))
 def metrics(idx,p,v):
  pp=np.clip(p[idx],1e-9,1);chosen=np.array([rows[i][1] for i in idx]);return {"positions":len(idx),"entropy":float(np.mean(-np.sum(pp*np.log(pp),1))),"chosen_action_probability":float(np.mean(pp[np.arange(len(idx)),chosen])),"raw_top_matches_mcts":float(np.mean(pp.argmax(1)==chosen)),"mover_value_mean":float(v[idx].mean()),"mover_value_abs_mean":float(np.abs(v[idx]).mean())}
 groups={"all":np.arange(len(rows)),"candidate_won":np.array([i for i,x in enumerate(rows) if x[2]==1]),"candidate_lost":np.array([i for i,x in enumerate(rows) if x[2]==0]),"candidate_drew":np.array([i for i,x in enumerate(rows) if x[2]==.5]),"few_legal":np.array([i for i,x in enumerate(rows) if x[3]<=10]),"many_legal":np.array([i for i,x in enumerate(rows) if x[3]>=30]),"early":np.array([i for i,x in enumerate(rows) if x[4]<.25]),"middle":np.array([i for i,x in enumerate(rows) if .25<=x[4]<.75]),"late":np.array([i for i,x in enumerate(rows) if x[4]>=.75])}
 report={"schema_version":1,"diagnostic_only":True,"source_results":[str(x.resolve()) for x in results],"sample_stride":stride,"models":{m:{g:metrics(idx,*pv) for g,idx in groups.items() if len(idx)} for m,pv in pred.items()}}
 a,b=pred["G1"][0],pred["G2"][0];report["g1_g2"]={"top1_agreement":float(np.mean(a.argmax(1)==b.argmax(1))),"mean_js":float(np.mean(.5*np.sum(a*np.log(np.clip(a/((a+b)/2),1e-9,None)),1)+.5*np.sum(b*np.log(np.clip(b/((a+b)/2),1e-9,None)),1)))}
 atomic_json_write(out,report);return report
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--results",nargs="+",type=Path,required=True);p.add_argument("--refs",nargs=2,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--stride",type=int,default=5);a=p.parse_args();print(json.dumps(run(a.root,a.results,a.refs,a.out,a.stride),indent=2))
if __name__=="__main__":main()
