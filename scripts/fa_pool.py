"""Rebuild the three final FA trajectory pools with their recorded seeds."""
from pathlib import Path
import sys,argparse,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/flash_van/KCM_SCGF_demo/architecture_comparison_20261012'
sys.path.insert(0,str(BASE/'src'))
import evaluate_architecture as e
p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');a=p.parse_args()
torch.set_num_threads(1)
checkpoint=BASE/'mlp_seed_2026101201/checkpoint_reverse_06000.pt'
ck,net,states,lh,bare,rates,escape=e.learned_tables(checkpoint,a.device)
err=e.validate_likelihood(net,ck['args'],ck['anchors'],lh,bare,escape,a.device)
for seed in [2026101211,2026101212,2026101213]:
 dest=BASE/f'final_mlp6000/seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
 if (dest/'trajectory_pool.npz').exists():raise SystemExit(f'Cache exists: {dest}')
 pool=e.make_pool(np.array(ck['anchors']),lh,bare,rates,escape,10000,20.,seed)
 np.savez_compressed(dest/'trajectory_pool.npz',**pool)
 print('Saved',dest,flush=True)
(BASE/'final_mlp6000/likelihood_validation.json').write_text(json.dumps({'max_logq_error':err}))
