"""Collate the pure-2p experiment without running games or changing aliases."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import numpy as np,torch
from colourwars.experiment import ExperimentStore,atomic_json_write

def loadj(p): return json.loads(Path(p).read_text())
def evaluation_summary(r):
    games=[g for o in r["openings"] for g in o["games"]]; lens=np.array([g["move_count"] for g in games])
    return {"evaluation_id":r["evaluation_id"],"wins":r["wins"],"draws":r["draws"],"losses":r["losses"],"games":r["attempted"],
      "opening_clusters":len(r["openings"]),"score":r["win_rate"],"confidence_interval":r["gate"]["confidence_interval"],
      "cap_rate":r["gate"]["cap_rate"],"seat_results":r["gate"]["seat_results"],"first_seat_score":r["gate"]["first_seat_score"],
      "diversity":r["gate"]["diversity"],"health":r["gate"]["health_status"],
      "length":{"mean":float(lens.mean()),"median":float(np.median(lens)),"p75":float(np.percentile(lens,75)),"p90":float(np.percentile(lens,90)),"p95":float(np.percentile(lens,95)),"max":int(lens.max())}}
def main():
 root=Path('python/colourwars/checkpoints/experiment_cap1200_v2');base=root/'diagnostics/exp-2p-g1-child';ev=root/'evaluations/diagnostic-exp-2p-g1-child'
 rs=[loadj(ev/x/'result.json') for x in ('exp-2p-vs-g1-seed-102101','exp-2p-vs-g1-seed-102102')]
 pairs=np.array(rs[0]['gate']['pair_scores']+rs[1]['gate']['pair_scores']);rng=np.random.default_rng(102103);means=np.empty(100000)
 for i in range(0,100000,1000): means[i:i+1000]=pairs[rng.integers(0,len(pairs),size=(1000,len(pairs)))].mean(1)
 pooled={"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"cluster_unit":"paired opening","opening_clusters":200,"games":400,
   "wins":sum(r['wins'] for r in rs),"draws":sum(r['draws'] for r in rs),"losses":sum(r['losses'] for r in rs),"score":float(pairs.mean()),
   "paired_cluster_bootstrap_95_ci":[float(np.quantile(means,.025)),float(np.quantile(means,.975))],"bootstrap_probability_above_0_5":float(np.mean(means>.5)),"bootstrap_seed":102103,"bootstrap_resamples":100000,
   "evaluations":[evaluation_summary(r) for r in rs]};atomic_json_write(base/'pooled-g1-evaluation.json',pooled)
 segment=torch.load(base/'selfplay-1500-2p.pt',map_location='cpu',weights_only=False);games=[]
 for i,g in enumerate(segment['games']):
  last=g[-1].value[:2]; capped=len(g)==1200 and not np.any(last==1); winner=None if capped else int(np.argmax(last))
  games.append({"game_index":i,"game_identity":f"EXP-2P-G1-CHILD-SP:{i}","generation_seed":segment['seed'],"num_players":2,"length":len(g),"terminal":not capped,"capped":capped,"winner":winner,"positions":len(g)})
 atomic_json_write(base/'selfplay-game-manifest.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"replay_segment_identity":"EXP-2P-G1-CHILD-SP","backend_seed_scope":"batch","games":games})
 pure=loadj(base/'pure-2p-replay-report.json');mixed=loadj(root/'diagnostics/overnight-g2/replay-report.json');p=pure['groups']['combined'];m=mixed['groups']['combined']
 def dist(x):
  c=x['value_target_counts'];t=sum(c.values());return {k:v/t for k,v in c.items()}
 comparison={"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,
   "official_mixed":{"position_share":{"2p":mixed['groups']['2p']['position_share'],"3p":mixed['groups']['3p']['position_share'],"4p":mixed['groups']['4p']['position_share']},"games":m['games'],"positions":m['positions'],"mean_length":m['mean_length'],"positions_per_game":m['positions']/m['games'],"policy_target_entropy":m['policy_target_entropy'],"mean_legal_actions":m['mean_legal_actions'],"value_target_distribution":dist(m),"capped_games":m['capped_games']},
   "pure_2p":{"position_share":{"2p":1.0,"3p":0.0,"4p":0.0},"games":p['games'],"positions":p['positions'],"mean_length":p['mean_length'],"positions_per_game":p['positions']/p['games'],"policy_target_entropy":p['policy_target_entropy'],"mean_legal_actions":p['mean_legal_actions'],"value_target_distribution":dist(p),"capped_games":p['capped_games'],"length_concentration":pure['length_concentration']}}
 atomic_json_write(base/'mixed-vs-pure-2p.json',comparison)
 g2=loadj(ev/'exp-2p-vs-g2-seed-102201/result.json');atomic_json_write(base/'evaluation-summary.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"g1":[evaluation_summary(r) for r in rs],"g1_pooled":pooled,"g2":evaluation_summary(g2)})
 store=ExperimentStore(root);child=store.load_checkpoint(base/'EXP-2P-G1-CHILD.pt');store.validate_checkpoint(child)
 state=store.load_run_state('cap1200-v2-from-legacy-iter52');official={r:{k:store.load_checkpoint(r).get(k) for k in ('model_id','generation_label','model_content_hash','checkpoint_content_hash')} for r in ('learner_latest','evaluation_champion','production')}
 atomic_json_write(base/'final-state.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"aliases":official,"active_attempt":state['active_attempt'],"next_generation_number":state['next_generation_number'],"g3_exists":False})
 files=[]
 for f in sorted(list(base.glob('*'))+[x for d in ev.iterdir() for x in d.glob('*.json')]):
  if f.is_file() and f.name!='artifact-index.json': files.append({"path":str(f.resolve()),"size_bytes":f.stat().st_size,"sha256":hashlib.sha256(f.read_bytes()).hexdigest()})
 atomic_json_write(base/'artifact-index.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"artifacts":files})
 print(json.dumps({"pooled":pooled,"g2":evaluation_summary(g2),"official":official,"artifact_count":len(files)},indent=2))
if __name__=='__main__':main()
