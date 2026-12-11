"""Create immutable diagnostic-only checkpoints with BatchNorm buffers swapped."""
from __future__ import annotations
import argparse, copy, json
from pathlib import Path
from colourwars.experiment import ExperimentStore, atomic_torch_write, checkpoint_content_hash, model_content_hash

def make(root,weights_ref,buffers_ref,model_id,out):
 s=ExperimentStore(root);w=s.load_checkpoint(weights_ref);b=s.load_checkpoint(buffers_ref);x=copy.deepcopy(w)
 keys=[]
 for k in x["model_state"]:
  if k.endswith("running_mean") or k.endswith("running_var") or k.endswith("num_batches_tracked"):
   x["model_state"][k]=b["model_state"][k].clone();keys.append(k)
 x["model_id"]=model_id;x["generation_label"]=model_id;x["run_id"]="diagnostic-overnight-g2";x["training_regime"]="diagnostic-bn-buffer-swap-not-trained";x["active_run_regime"]="diagnostic-bn-buffer-swap-not-trained"
 x["training_config"]={"diagnostic_only":True,"promotion_eligible":False,"weight_source":w["model_id"],"batchnorm_buffer_source":b["model_id"],"swapped_keys":keys}
 x["model_content_hash"]=model_content_hash(x["model_state"]);x.pop("checkpoint_content_hash",None);x["checkpoint_content_hash"]=checkpoint_content_hash(x);atomic_torch_write(out,x);return x
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--weights",required=True);p.add_argument("--buffers",required=True);p.add_argument("--model-id",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();x=make(a.root,a.weights,a.buffers,a.model_id,a.out);print(json.dumps({"model_id":x["model_id"],"model_content_hash":x["model_content_hash"],"checkpoint_content_hash":x["checkpoint_content_hash"],"training_config":x["training_config"]},indent=2))
if __name__=="__main__":main()
