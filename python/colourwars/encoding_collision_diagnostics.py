"""Probe whether reachable rule states collapse to one neural encoding."""
from __future__ import annotations
import argparse, collections, hashlib, json, random
from pathlib import Path
from colourwars.env import ColourWarsEnv
from colourwars.experiment import atomic_json_write

def signature(env):
    s=env.state;n=env.num_players;me=s.current_player_index
    return tuple((s.players[(me+i)%n].active,s.players[(me+i)%n].has_moved) for i in range(n))
def run(games,cap,seed,out):
    rng=random.Random(seed); seen={}; stats=collections.defaultdict(collections.Counter);examples=[]
    for n in (2,3,4):
      for gi in range(games):
        env=ColourWarsEnv(n)
        for ply in range(cap):
          key=hashlib.blake2b(env.encode_state().tobytes(),digest_size=16).digest(); sig=signature(env); stats[n]["positions"]+=1
          if key in seen:
            stats[n]["duplicate_encodings"]+=1
            old=seen[key]
            if old!=sig:
              stats[n]["hidden_state_disagreements"]+=1
              if len(examples)<20:examples.append({"players":n,"game":gi,"ply":ply,"first_signature":old,"second_signature":sig,"encoding_hash":key.hex()})
          else:seen[key]=sig
          moves=env.legal_moves()
          if env.done or not moves:break
          env=env.step(rng.choice(moves))
    report={"schema_version":1,"diagnostic_only":True,"random_legal_games_per_player_count":games,"cap":cap,"seed":seed,"stats":{f"{n}p":dict(x) for n,x in stats.items()},"examples":examples,
      "scope":"Random reachable-state probe; replay lacks raw hidden metadata, so this measures reachable collisions rather than attributing replay tensor duplicates."}
    atomic_json_write(out,report);return report
def main():
 p=argparse.ArgumentParser();p.add_argument("--games",type=int,default=3000);p.add_argument("--cap",type=int,default=500);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.games,a.cap,a.seed,a.out),indent=2))
if __name__=="__main__":main()
