"""Isolated diagnostic children. Never writes ExperimentStore models or aliases."""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from colourwars.env import MAX_PLAYERS
from colourwars.experiment import ExperimentStore, atomic_torch_write, load_into_training, make_checkpoint_bundle
from colourwars.network import ColourWarsNet
from colourwars.train import ReplayDataset, train_epoch

def fixed_update_child(root:Path,parent_ref:str,segments:list[Path],epochs:int,seed:int,out:Path,model_id:str,balance_player_count:bool=False):
    if out.exists(): raise FileExistsError(out)
    parent=ExperimentStore(root).load_checkpoint(parent_ref);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=ColourWarsNet().to(device);opt=torch.optim.Adam(net.parameters(),lr=.0007,weight_decay=1e-4);load_into_training(parent,net,opt)
    random.seed(seed);np.random.seed(seed%2**32);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    replay=[]
    for path in segments:
      seg=torch.load(path,map_location="cpu",weights_only=False)
      replay.extend({"source_model_id":seg["source_model_id"],"attempt_id":seg["attempt_id"],"segment":str(path.resolve()),"game_index":i,"examples":g} for i,g in enumerate(seg["games"]))
    flat=[e for g in replay for e in g["examples"]]; dataset=ReplayDataset(flat,symmetry_augment=True)
    counts=None
    if balance_player_count:
      players=np.array([int(np.argmax(e.state[MAX_PLAYERS+2:MAX_PLAYERS+5,0,0]))+2 for e in flat]);counts={int(n):int((players==n).sum()) for n in (2,3,4)}
      weights=torch.tensor([1.0/counts[int(n)] for n in players],dtype=torch.double)
      gen=torch.Generator().manual_seed(seed);sampler=WeightedRandomSampler(weights,len(flat),replacement=True,generator=gen)
      loader=DataLoader(dataset,batch_size=64,sampler=sampler)
    else: loader=DataLoader(dataset,batch_size=64,shuffle=True)
    metrics=[];started=time.time()
    for ep in range(epochs):
      t=time.time();m=train_epoch(net,loader,opt,device);m.update(epoch=ep+1,runtime_seconds=time.time()-t,learning_rate=.0007);metrics.append(m);print(m,flush=True)
    bundle=make_checkpoint_bundle(net=net,optimizer=opt,run_id="diagnostic-overnight-g2",attempt_id=0,learner_generation=2,parent=parent,
      training_config={"diagnostic_only":True,"promotion_eligible":False,"hypothesis":("2-player promotion may be harmed by 80% multiplayer position weighting" if balance_player_count else "G2 regression may result from optimizer exposure growing with replay size"),"epochs":epochs,"batch_size":64,"symmetry_augment":True,"lr":.0007,"seed":seed,"player_count_balanced":balance_player_count,"source_position_counts":counts},
      selfplay_config={"new_selfplay":False,"segments":[str(x.resolve()) for x in segments]},replay=replay,
      replay_metadata={"game_count":len(replay),"position_count":len(flat),"segments":[str(x.resolve()) for x in segments]},repo_root=Path(__file__).resolve().parents[2],
      model_id=model_id,training_metrics={"epochs":metrics,"runtime_seconds":time.time()-started},
      training_regime="diagnostic-ablation-not-official",active_run_regime="diagnostic-ablation-not-official",generation_label=model_id,parent_generation_label="G1",naming_series="EXP",schedule_iteration=54)
    atomic_torch_write(out,bundle);return bundle
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--parent",required=True);p.add_argument("--segments",nargs="+",type=Path,required=True);p.add_argument("--epochs",type=int,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--model-id",default="EXP-fixed-update-G2");p.add_argument("--balance-player-count",action="store_true");a=p.parse_args();b=fixed_update_child(a.root,a.parent,a.segments,a.epochs,a.seed,a.out,a.model_id,a.balance_player_count);print(json.dumps({k:b[k] for k in ['model_id','model_content_hash','checkpoint_content_hash','training_metrics']},indent=2))
if __name__=="__main__":main()
