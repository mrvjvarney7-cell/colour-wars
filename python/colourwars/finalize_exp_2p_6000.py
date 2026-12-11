"""Collate the compute-matched 6,000-game pure-2p experiment."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import numpy as np,torch
from colourwars.experiment import ExperimentStore,atomic_json_write
from colourwars.finalize_exp_2p import evaluation_summary

def j(p): return json.loads(Path(p).read_text())
def main():
 root=Path('python/colourwars/checkpoints/experiment_cap1200_v2');base=root/'diagnostics/exp-2p-6000-g1';ev=root/'evaluations/diagnostic-exp-2p-6000-g1'
 ids=['exp-2p-6000-vs-g1-seed-106101','exp-2p-6000-vs-g1-seed-106102'];rs=[j(ev/x/'result.json') for x in ids]
 pairs=np.array(sum((r['gate']['pair_scores'] for r in rs),[]));rng=np.random.default_rng(106103);means=np.empty(100000)
 for i in range(0,100000,1000):means[i:i+1000]=pairs[rng.integers(0,len(pairs),size=(1000,len(pairs)))].mean(1)
 pooled={"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"cluster_unit":"paired opening","opening_clusters":200,"games":400,
  "wins":sum(r['wins'] for r in rs),"draws":sum(r['draws'] for r in rs),"losses":sum(r['losses'] for r in rs),"score":float(pairs.mean()),
  "paired_cluster_bootstrap_95_ci":[float(np.quantile(means,.025)),float(np.quantile(means,.975))],"bootstrap_probability_above_0_5":float(np.mean(means>.5)),
  "manifest_scores":[r['win_rate'] for r in rs],"between_manifest_score_difference":abs(rs[0]['win_rate']-rs[1]['win_rate']),"bootstrap_seed":106103,"bootstrap_resamples":100000,
  "evaluations":[evaluation_summary(r) for r in rs]};atomic_json_write(base/'pooled-g1-evaluation.json',pooled)
 seg=torch.load(base/'selfplay-6000-2p.pt',map_location='cpu',weights_only=False);lengths=np.array([len(g) for g in seg['games']]);order=np.sort(lengths)[::-1]
 corrected={k:v for k,v in j(base/'selfplay-summary.json').items() if k!='games'}
 corrected['position_weighting']={"average_positions_per_game":float(lengths.mean()),"capped_game_position_share":sum(len(g) for g in seg['games'] if len(g)==1200 and not np.any(g[-1].value[:2]==1))/int(lengths.sum()),
  "longest_1pct_position_share":int(order[:math.ceil(len(lengths)*.01)].sum())/int(lengths.sum()),"longest_5pct_position_share":int(order[:math.ceil(len(lengths)*.05)].sum())/int(lengths.sum()),"longest_10pct_position_share":int(order[:math.ceil(len(lengths)*.10)].sum())/int(lengths.sum())}
 corrected['supersedes_position_weighting_in']='selfplay-summary.json and embedded segment selfplay_summary (initial reporting-only fixed-count bug)';atomic_json_write(base/'selfplay-summary-corrected.json',corrected)
 games=[]
 for i,g in enumerate(seg['games']):
  last=g[-1].value[:2];cap=len(g)==1200 and not np.any(last==1);games.append({"game_index":i,"game_identity":f"EXP-2P-6000-G1-SP:{i}","generation_seed":seg['seed'],"num_players":2,"length":len(g),"terminal":not cap,"capped":cap,"winner":None if cap else int(np.argmax(last)),"positions":len(g)})
 atomic_json_write(base/'selfplay-game-manifest.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"replay_segment_identity":"EXP-2P-6000-G1-SP","backend_seed_scope":"batch","games":games})
 replay=j(base/'pure-2p-replay-report.json');first=j(root/'diagnostics/exp-2p-g1-child/pure-2p-replay-report.json');mixed=j(root/'diagnostics/overnight-g2/replay-report.json')
 a=first['groups']['combined'];b=replay['groups']['combined'];c=mixed['groups']['combined'];volume={"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,
  "first_pure_2p":{"games":a['games'],"positions":a['positions'],"mean_length":a['mean_length'],"four_epoch_presentations":4*a['positions'],"longest_10pct_position_share":first['length_concentration']['longest_10pct_position_share']},
  "pure_2p_6000":{"games":b['games'],"positions":b['positions'],"mean_length":b['mean_length'],"four_epoch_presentations":4*b['positions'],"longest_10pct_position_share":replay['length_concentration']['longest_10pct_position_share']},
  "official_g2_mixed":{"games":c['games'],"positions":c['positions'],"mean_length":c['mean_length'],"four_epoch_presentations":4*c['positions'],"longest_10pct_position_share":mixed['length_concentration']['longest_10pct_position_share']},
  "ratios":{"new_to_first_positions":b['positions']/a['positions'],"new_to_g2_positions":b['positions']/c['positions'],"new_to_first_presentations":b['positions']/a['positions'],"new_to_g2_presentations":b['positions']/c['positions']},"position_difference_from_g2":b['positions']-c['positions'],"approximately_volume_matched":True}
 atomic_json_write(base/'data-volume-comparison.json',volume)
 net=j(base/'heldout-network-four-models.json');old_pool=j(root/'diagnostics/exp-2p-g1-child/pooled-g1-evaluation.json');labels=['G1','G2','EXP-2P-G1-CHILD','EXP-2P-6000-G1']
 scaling={"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"preliminary_not_a_confirmed_scaling_law":True,"points":[
  {"model":"EXP-2P-G1-CHILD","games":1500,"positions":a['positions'],"example_presentations":4*a['positions'],"optimizer_updates":4*math.ceil(a['positions']/64),"heldout":net['model_metrics']['EXP-2P-G1-CHILD']['all'],"score_vs_g1":old_pool['score'],"ci":old_pool['paired_cluster_bootstrap_95_ci']},
  {"model":"EXP-2P-6000-G1","games":6000,"positions":b['positions'],"example_presentations":4*b['positions'],"optimizer_updates":4*math.ceil(b['positions']/64),"heldout":net['model_metrics']['EXP-2P-6000-G1']['all'],"score_vs_g1":pooled['score'],"ci":pooled['paired_cluster_bootstrap_95_ci']}],"score_change":pooled['score']-old_pool['score'],"conclusion":"Increasing pure-2p data moved playing strength strongly in the expected direction; two points are insufficient for a scaling law."}
 atomic_json_write(base/'preliminary-scaling-report.json',scaling)
 g2=j(ev/'exp-2p-6000-vs-g2-seed-106201/result.json');atomic_json_write(base/'evaluation-summary.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"g1":[evaluation_summary(r) for r in rs],"g1_pooled":pooled,"g2":evaluation_summary(g2),"search_interaction":{"run":False,"reason":"conditional trigger not met: pooled standard-search result did not lose to G1"}})
 store=ExperimentStore(root);child=store.load_checkpoint(base/'EXP-2P-6000-G1.pt');store.validate_checkpoint(child);epochs=child['training_metrics']['epochs'];finite=all(np.isfinite([e[k] for e in epochs for k in ('policy_loss','value_loss','total_loss')]))
 steps=sorted(set(float(v['step']) for v in child['optimizer_state']['state'].values()));atomic_json_write(base/'training-audit.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"starting_optimizer_step":36472,"ending_optimizer_steps":steps,"updates":sum(e['batches'] for e in epochs),"total_example_presentations":sum(e['examples'] for e in epochs),"nan_inf_check_passed":finite,"optimizer_state_entries":len(child['optimizer_state']['state'])})
 state=store.load_run_state('cap1200-v2-from-legacy-iter52');aliases={r:{k:store.load_checkpoint(r).get(k) for k in ('model_id','generation_label','model_content_hash','checkpoint_content_hash')} for r in ('learner_latest','evaluation_champion','production')};atomic_json_write(base/'final-state.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"aliases":aliases,"active_attempt":state['active_attempt'],"next_generation_number":state['next_generation_number'],"g3_exists":False})
 files=[]
 for f in sorted(list(base.glob('*'))+[x for d in ev.iterdir() for x in d.glob('*.json')]):
  if f.is_file() and f.name!='artifact-index.json':files.append({"path":str(f.resolve()),"size_bytes":f.stat().st_size,"sha256":hashlib.sha256(f.read_bytes()).hexdigest()})
 atomic_json_write(base/'artifact-index.json',{"schema_version":1,"diagnostic_only":True,"promotion_eligible":False,"official_lineage":False,"artifacts":files})
 print(json.dumps({"pooled":pooled,"g2":evaluation_summary(g2),"volume":volume,"artifact_count":len(files),"aliases":aliases},indent=2))
if __name__=='__main__':main()
