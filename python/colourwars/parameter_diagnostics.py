"""Read-only checkpoint parameter and optimizer-continuity comparison."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from colourwars.experiment import ExperimentStore, atomic_json_write

def group(k):
    if k.startswith("policy_"): return "policy_head"
    if k.startswith("value_"): return "value_head"
    return "trunk"
def movement(a,b):
    sums={g:[0.,0.,0] for g in ("trunk","policy_head","value_head","all")}
    by={}
    for k,x in a.items():
        if not x.is_floating_point():
            continue
        y=b[k]; d=(y-x).float(); xx=x.float()
        rec={"parent_norm":float(xx.norm()),"delta_norm":float(d.norm()),"relative":float(d.norm()/(xx.norm()+1e-12))}
        by[k]=rec
        for g in (group(k),"all"):
            sums[g][0]+=float((xx*xx).sum());sums[g][1]+=float((d*d).sum());sums[g][2]+=x.numel()
    return {"groups":{g:{"parent_l2":v[0]**.5,"delta_l2":v[1]**.5,"relative_l2":((v[1]/v[0])**.5 if v[0] else None),"parameters":v[2]} for g,v in sums.items()},"parameters":by}
def opt(b):
    o=b.get("optimizer_state") or {}; states=o.get("state",{}); steps=sorted(set(float(v["step"]) for v in states.values() if "step" in v))
    return {"present":bool(states),"state_entries":len(states),"steps":steps,"param_groups":o.get("param_groups",[]),
      "exp_avg_l2":sum(float((v.get("exp_avg",torch.tensor(0.)).float()**2).sum()) for v in states.values())**.5,
      "exp_avg_sq_sum":sum(float(v.get("exp_avg_sq",torch.tensor(0.)).float().sum()) for v in states.values())}
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--refs",nargs=3,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();s=ExperimentStore(a.root);bs=[s.load_checkpoint(x) for x in a.refs]
    r={"schema_version":1,"diagnostic_only":True,"models":[{"id":b["model_id"],"label":b.get("generation_label"),"hash":b["model_content_hash"],"parent":b.get("parent_model_id"),"lr":b.get("lr_state"),"optimizer":opt(b)} for b in bs],"i52_to_g1":movement(bs[0]["model_state"],bs[1]["model_state"]),"g1_to_g2":movement(bs[1]["model_state"],bs[2]["model_state"])}
    atomic_json_write(a.out,r);print(json.dumps({"models":r["models"],"i52_to_g1":r["i52_to_g1"]["groups"],"g1_to_g2":r["g1_to_g2"]["groups"]},indent=2,default=str))
if __name__=="__main__":main()
