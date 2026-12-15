"""One predeclared network per temperature interval, pure variational extension."""
from pathlib import Path as _PortablePath  # repository-relative execution
from pathlib import Path
import json, hashlib, sys
import numpy as np
sys.path.insert(0,str((_PortablePath(__file__).resolve().parents[2] / "experiments")/'flash_van_mpvan'))
from wpe_van.model import ModelConfig
from wpe_van.training import train, TrainConfig
from wpe_van.estimation import build_pool

ROOT=(_PortablePath(__file__).resolve().parents[2] / "experiments")/'flash_van_mpvan'
OUT=ROOT/'runs/figure_single360k_20261013'
OUT.mkdir(parents=True,exist_ok=True)
protocol={'training_seed':11,'extra_steps':4000,'training_objective':'on-policy variational reverse KL',
          'forward_KL':False,'exact_reference_in_training':False,'checkpoint_rule':'last step',
          'n_eval':360000,'sampling_repetitions':1,'bootstrap':200,'original_files_modified':False}
(OUT/'plan.json').write_text(json.dumps(protocol,indent=2))
for ri,region in enumerate(['warm','cold']):
    parent=ROOT/'runs/ensemble_v1'/region/'seed11/final.pt'
    config=json.loads(parent.with_name('config.json').read_text())
    dest=OUT/region
    dest.mkdir(exist_ok=True)
    digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    (dest/'parent.json').write_text(json.dumps({'path':str(parent),'sha256':digest,'original_steps':config['train']['steps']},indent=2))
    cfg=TrainConfig(steps=4000,anneal_steps=0,batch_per_anchor=256,lr=5e-5,min_lr=1e-5,
                    early_stop=False,seed=11,device='cuda:0',eval_every=500)
    ckpt=dest/'extended/final.pt'
    if not ckpt.exists():
        train(ROOT/'runs/instance0/instance.npz',config['betas'],dest/'extended',
              ModelConfig(**config['model']),cfg,initial_checkpoint=parent)
    for label,path,seed in [('baseline',parent,2026101311+ri),('extended',ckpt,2026101311+ri)]:
        pool_path=dest/(label+'_pool.npz')
        if not pool_path.exists():
            build_pool(ROOT/'runs/instance0/instance.npz',[path],360000//len(config['betas']),
                       pool_path,seed,device='cuda:0',batch=2048)
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==digest
    (OUT/'status.json').write_text(json.dumps({'last_completed_region':region,'state':'preparing' if ri==0 else 'complete'},indent=2))
print('PREPARATION_COMPLETE',flush=True)
