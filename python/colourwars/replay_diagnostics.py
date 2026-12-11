"""Read-only diagnostics for persisted whole-game replay segments."""
from __future__ import annotations

import argparse, collections, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from colourwars.env import MAX_PLAYERS
from colourwars.experiment import atomic_json_write

def _nplayers(s): return int(np.argmax(s[MAX_PLAYERS+2:MAX_PLAYERS+5,0,0]))+2
def _gini(x):
    x=np.sort(np.asarray(x,dtype=float)); n=len(x)
    return float((2*np.arange(1,n+1)-n-1).dot(x)/(n*x.sum())) if x.sum() else 0.0

def analyse(paths:list[Path], out:Path):
    games=[]; encoded={}; duplicate_positions=disagree_value=disagree_policy=0
    collision_by_players=collections.defaultdict(lambda: collections.Counter())
    source_summaries=[]
    for path in paths:
        seg=torch.load(path,map_location="cpu",weights_only=False); local=[]
        for gi,game in enumerate(seg["games"]):
            n=_nplayers(game[0].state); length=len(game); capped=length==1200
            pents=[]; legals=[]; vals=[]
            for ex in game:
                p=np.asarray(ex.policy); pents.append(float(-(np.clip(p,1e-9,1)*np.log(np.clip(p,1e-9,1))).sum()))
                legal=((ex.state[MAX_PLAYERS]==0)|(ex.state[0]>0)).reshape(-1); legals.append(int(legal.sum())); vals.append(np.asarray(ex.value))
                key=hashlib.blake2b(np.ascontiguousarray(ex.state).tobytes(),digest_size=16).digest()
                ph=hashlib.blake2b(np.ascontiguousarray(p).tobytes(),digest_size=8).digest()
                vh=hashlib.blake2b(np.ascontiguousarray(ex.value).tobytes(),digest_size=8).digest()
                if key in encoded:
                    duplicate_positions+=1; oldv,oldp=encoded[key]
                    disagree_value += oldv != vh; disagree_policy += oldp != ph
                    collision_by_players[n]["duplicates"]+=1
                    collision_by_players[n]["value_disagreements"]+=oldv != vh
                    collision_by_players[n]["policy_disagreements"]+=oldp != ph
                else: encoded[key]=(vh,ph)
            a=np.stack(vals); active=a[:,:n]
            rec={"source_attempt":seg["attempt_id"],"source_model_id":seg["source_model_id"],"game_index":gi,"players":n,"length":length,"capped":capped,
                 "policy_target_entropy":float(np.mean(pents)),"legal_actions":float(np.mean(legals)),
                 "value_neg":int((active<0).sum()),"value_zero":int((active==0).sum()),"value_pos":int((active>0).sum())}
            games.append(rec);local.append(rec)
        source_summaries.append({"path":str(path.resolve()),"attempt_id":seg["attempt_id"],"source_model_id":seg["source_model_id"],"games":len(local),"positions":sum(x["length"] for x in local)})
        del seg
    lengths=np.array([g["length"] for g in games]); total=int(lengths.sum()); order=np.argsort(lengths)[::-1]
    def summarize(sub):
        if not sub:
            return {"games":0,"positions":0,"position_share":0.0,"mean_length":None,"median_length":None,
                    "capped_games":0,"policy_target_entropy":None,"mean_legal_actions":None,
                    "value_target_counts":{"negative":0,"neutral":0,"positive":0}}
        lens=np.array([g["length"] for g in sub]); pos=max(1,int(lens.sum()))
        return {"games":len(sub),"positions":int(lens.sum()),"position_share":float(lens.sum()/total),"mean_length":float(lens.mean()),"median_length":float(np.median(lens)),
                "capped_games":sum(g["capped"] for g in sub),"policy_target_entropy":float(np.average([g["policy_target_entropy"] for g in sub],weights=lens)),
                "mean_legal_actions":float(np.average([g["legal_actions"] for g in sub],weights=lens)),
                "value_target_counts":{"negative":sum(g["value_neg"] for g in sub),"neutral":sum(g["value_zero"] for g in sub),"positive":sum(g["value_pos"] for g in sub)}}
    groups={"combined":summarize(games)}
    for a in sorted(set(g["source_attempt"] for g in games)): groups[f"attempt_{a}"]=summarize([g for g in games if g["source_attempt"]==a])
    for n in (2,3,4): groups[f"{n}p"]=summarize([g for g in games if g["players"]==n])
    for name,lo,hi in [("le300",0,300),("301_600",301,600),("601_900",601,900),("901_1200",901,1200)]: groups[name]=summarize([g for g in games if lo<=g["length"]<=hi])
    concentration={}
    for pct in (1,5,10):
        k=math.ceil(len(games)*pct/100); concentration[f"longest_{pct}pct_position_share"]=float(lengths[order[:k]].sum()/total)
    report={"schema_version":1,"diagnostic_only":True,"segments":source_summaries,"groups":groups,
      "length_concentration":{**concentration,"gini":_gini(lengths)},
      "encoded_state_collisions":{"positions":total,"unique_encoded_states":len(encoded),"duplicate_occurrences":duplicate_positions,
        "duplicate_occurrence_rate":duplicate_positions/total,"value_target_disagreements":disagree_value,"policy_target_disagreements":disagree_policy,
        "by_player_count":{f"{n}p":dict(c) for n,c in sorted(collision_by_players.items())},
        "limitation":"Replay stores encoded tensors, not rule states; collisions caused by omitted active-player metadata cannot be distinguished from ordinary revisits post hoc."}}
    atomic_json_write(out,report); return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--segments",nargs="+",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    print(json.dumps(analyse(a.segments,a.out),indent=2))
if __name__=="__main__":main()
