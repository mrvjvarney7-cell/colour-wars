"""Sample replay collisions after canonical D4 transformation (read-only)."""
from __future__ import annotations
import argparse, collections, hashlib, json
from pathlib import Path
import numpy as np, torch
from colourwars.board_symmetry import transform_policy, transform_state, valid_symmetries
from colourwars.env import MAX_PLAYERS
from colourwars.experiment import atomic_json_write

def run(paths,stride,out):
 seen={};stats=collections.defaultdict(collections.Counter);position=0
 for path in paths:
  seg=torch.load(path,map_location="cpu",weights_only=False)
  for game in seg["games"]:
   for ex in game:
    take=position%stride==0;position+=1
    if not take:continue
    candidates=[]
    for sym in valid_symmetries(7,7):
      s=np.ascontiguousarray(transform_state(ex.state,sym)); candidates.append((s.tobytes(),sym,s))
    _,sym,s=min(candidates,key=lambda x:x[0]); p=np.ascontiguousarray(transform_policy(ex.policy,sym,7,7));n=int(np.argmax(s[MAX_PLAYERS+2:MAX_PLAYERS+5,0,0]))+2
    key=hashlib.blake2b(s.tobytes(),digest_size=16).digest();ph=hashlib.blake2b(p.tobytes(),digest_size=8).digest();vh=hashlib.blake2b(np.ascontiguousarray(ex.value).tobytes(),digest_size=8).digest();stats[n]["sampled"]+=1
    if key in seen:
      stats[n]["duplicates"]+=1;ov,op=seen[key];stats[n]["value_disagreements"]+=ov!=vh;stats[n]["policy_disagreements"]+=op!=ph
    else:seen[key]=(vh,ph)
  del seg
 report={"schema_version":1,"diagnostic_only":True,"stride":stride,"total_replay_positions":position,"sampled_positions":sum(x["sampled"] for x in stats.values()),"unique_canonical_states":len(seen),"by_player_count":{f"{n}p":dict(x) for n,x in stats.items()}}
 atomic_json_write(out,report);return report
def main():
 p=argparse.ArgumentParser();p.add_argument("--segments",nargs="+",type=Path,required=True);p.add_argument("--stride",type=int,default=10);p.add_argument("--out",type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.segments,a.stride,a.out),indent=2))
if __name__=="__main__":main()
