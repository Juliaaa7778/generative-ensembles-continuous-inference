"""Restore model and optimizer settings from the frozen checkpoint metadata."""
from pathlib import Path
import json,sys,argparse
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/flash_van_mpvan'
sys.path.insert(0,str(BASE))
from wpe_van.model import ModelConfig
from wpe_van.training import train,TrainConfig
from wpe_van.estimation import build_pool
p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--pool-only',action='store_true');a=p.parse_args()
meta=json.loads((ROOT/'configs/checkpoints.json').read_text())
for i,region in enumerate(['warm','cold']):
 parent=BASE/f'runs/ensemble_v1/{region}/seed11/final.pt'
 final=BASE/f'runs/figure_single360k_20261013/{region}/extended/final.pt'
 if not a.pool_only:
  for path,initial in [(parent,None),(final,parent)]:
   if path.exists():raise SystemExit(f'{path} already exists; use a fresh checkout for retraining.')
   m=meta['flash_van_mpvan/'+str(path.relative_to(BASE))]
   tc=dict(m['train_config']);tc['device']=a.device
   train(BASE/'runs/instance0/instance.npz',m['betas'],path.parent,ModelConfig(**m['config']),TrainConfig(**tc),initial_checkpoint=initial)
 else:
  m=meta['flash_van_mpvan/'+str(final.relative_to(BASE))]
  out=final.parent.parent/'extended_pool.npz'
  if out.exists():raise SystemExit(f'{out} exists; preserve the frozen cache or use a fresh checkout.')
  build_pool(BASE/'runs/instance0/instance.npz',[final],360000//len(m['betas']),out,2026101311+i,device=a.device,batch=2048)
