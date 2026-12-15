"""Frozen MLP6000 independent pools and paired full-pipeline bootstrap."""
import os,sys,json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
import torch
import evaluate_architecture as e
root=Path(__file__).resolve().parent.parent
source=root.parent
out=root/'final_mlp6000'
out.mkdir(exist_ok=True)
checkpoint=root/'mlp_seed_2026101201/checkpoint_reverse_06000.pt'
ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert ck['completed']==6000 and ck['stage']=='reverse'
assert ck['protocol']['forward_steps']==0
sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
seeds=[2026101211,2026101212,2026101213]
protocol=dict(checkpoint=str(checkpoint),sha256=sha,training_steps=6000,forward_steps=0,
    training_seed=2026101201,training_seed_replicates=1,pool_seeds=seeds,n_per_anchor=10000,
    target_points=81,n_boot_per_pool=200,aggregate='mean across three independent trajectory pools; pair independently bootstrapped pools by replicate index',
    uncertainty='fixed-network full-pipeline within-anchor bootstrap, not training-seed variation')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
torch.set_num_threads(1)
ck,net,states,lh,bare,rates,escape=e.learned_tables(checkpoint,'cuda:0')
err=e.validate_likelihood(net,ck['args'],ck['anchors'],lh,bare,escape,'cuda:0')
(out/'likelihood_validation.json').write_text(json.dumps(dict(max_logq_error=err)))
print('field and path likelihood validated',err,flush=True)
jobs=[]
for seed in seeds:
 dest=out/f'seed_{seed}';dest.mkdir(exist_ok=True)
 poolfile=dest/'trajectory_pool.npz'
 if not poolfile.exists():
  pool=e.make_pool(np.array(ck['anchors']),lh,bare,rates,escape,10000,20.,seed)
  np.savez_compressed(poolfile,**pool)
 print('pool saved',seed,flush=True)
 log=(dest/'bootstrap.log').open('w')
 job=subprocess.Popen([sys.executable,str(source/'kcm_joint_bootstrap.py'),'--pool',str(poolfile),'--out',str(dest),'--n-boot','200','--workers','16','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
 jobs.append((seed,job,log))
 print('bootstrap started',seed,job.pid,flush=True)
for seed,job,log in jobs:
 code=job.wait();log.close()
 if code:raise RuntimeError(f'bootstrap failed seed {seed}, code {code}')
print('ALL_POOLS_AND_BOOTSTRAP_COMPLETE',flush=True)
(out/'complete.json').write_text(json.dumps(dict(completed=time.time(),checkpoint_sha256=sha)))
