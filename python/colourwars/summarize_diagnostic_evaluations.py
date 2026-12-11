"""Summarise persisted paired-evaluation artifacts without rerunning games."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from colourwars.experiment import atomic_json_write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def one(p):
 d=json.loads(p.read_text());games=[g for o in d["openings"] for g in o["games"]];lens=np.array([g["move_count"] for g in games]);gate=d["gate"]
 seats={}
 for seat in (0,1):
  ss=[g for g in games if g["candidate_seat"]==seat];ll=np.array([g["move_count"] for g in ss]);seats[str(seat)]={"score":float(np.mean([g["candidate_score"] for g in ss])),"mean_length":float(ll.mean()),"median_length":float(np.median(ll))}
 fallback=p.with_name(p.name.replace("-result.json","-openings.json")) if p.name.endswith("-result.json") else p.parent/"openings.json"
 manifest=Path(d.get("opening_manifest",fallback))
 return {"evaluation_id":d["evaluation_id"],"path":str(p.resolve()),"manifest":str(manifest.resolve()),"manifest_sha256":sha(manifest),"candidate":d["candidate_identity"],"opponent":d["opponent_identity"],"openings":gate["number_of_openings"],"games":gate["number_of_games"],"wins":d["wins"],"draws":d["draws"],"losses":d["losses"],"score":gate["pair_mean_score"],"ci":gate["confidence_interval"],"cap_rate":gate["cap_rate"],"health":gate["health_status"],"length":{"mean":float(lens.mean()),"median":float(np.median(lens)),"p75":float(np.percentile(lens,75)),"p90":float(np.percentile(lens,90)),"p95":float(np.percentile(lens,95)),"max":int(lens.max())},"seats":seats,"first_seat_score":gate["first_seat_score"],"diversity":gate["diversity"]}
def main():
 p=argparse.ArgumentParser();p.add_argument("--results",nargs="+",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r={"schema_version":1,"diagnostic_only":True,"evaluations":[one(x) for x in a.results]};atomic_json_write(a.out,r);print(json.dumps(r,indent=2))
if __name__=="__main__":main()
