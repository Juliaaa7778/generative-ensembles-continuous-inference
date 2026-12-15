"""Single-GPU staged experiment: 3 seeds per region, ensemble, independent pools.

Runs only after tests and the GPU correctness gate have passed. Status is written
atomically. Reuse requires an explicit existing completed summary; training
failures are never treated as completed models.
"""
import argparse,contextlib,hashlib,json,os,time,traceback
from pathlib import Path
import numpy as np
from wpe_van.physics import WPE
from wpe_van.model import ModelConfig,load_model
from wpe_van.training import TrainConfig,train,configure_torch
from wpe_van.estimation import build_pool,evaluate_pools


def write_json(path,data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(path)


def run(args):
    root=Path(args.out)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f'Choose a new empty output directory: {root}')
    configure_torch()
    root.mkdir(parents=True,exist_ok=True)
    folder=Path(args.experiment); spec=json.loads((folder/'experiment.json').read_text())
    ins=WPE.load(folder/'instance.npz')
    source_hash=hashlib.sha256()
    for p in sorted(Path('wpe_van').glob('*.py')): source_hash.update(p.read_bytes())
    settings={'seeds':[11,23,37],'warm':{'width':64,'steps':5000,'anneal_steps':1000,'start_beta':.05},
              'cold':{'width':128,'steps':8000,'anneal_steps':2000,'start_beta':.25},
              'batch_per_anchor':256,'pilot_per_component':2000,'eval_per_component':5000,
              'replicates':3,'mh_steps':50000,'burnin':2000,
              'code_hash':source_hash.hexdigest(),'instance_hash':ins.digest,
              'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'use_checkpoint':'final.pt'}
    write_json(root/'settings.json',settings)
    status={'state':'running','started_unix':time.time(),'completed_models':[],'results':{}}
    write_json(root/'status.json',status)
    try:
        for region in ['warm','cold']:
            cfg=settings[region]; betas=spec['regions'][region]['betas']; ckpts=[]
            for seed in settings['seeds']:
                target=root/region/f'seed{seed}'
                status.update(stage='training',region=region,seed=seed)
                write_json(root/'status.json',status)
                mc=ModelConfig(n=ins.n,beta_bins=len(betas),token_dim=cfg['width']//4,
                               pos_dim=cfg['width']*3//4,layers=2,heads=4,z2=True)
                tc=TrainConfig(steps=cfg['steps'],anneal_steps=cfg['anneal_steps'],start_beta=cfg['start_beta'],
                               batch_per_anchor=256,eval_every=500,eval_samples=8192,
                               patience=6,min_post_anneal=1500 if region=='warm' else 2500,
                               device='cuda:0',seed=seed)
                target.mkdir(parents=True,exist_ok=True)
                with (target/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                    result=train(folder/'instance.npz',betas,target,mc,tc)
                ckpts.append(target/'final.pt')
                status['completed_models'].append({'region':region,'seed':seed,
                         'steps':result['completed_steps'],'seconds':result['wall_seconds'],
                         'parameters':result['parameters'],'plateau_stopped':result['plateau_stopped']})
                write_json(root/'status.json',status)
            status['results'][region]=[]
            for rep in range(settings['replicates']):
                status.update(stage='pool_and_estimation',region=region,replicate=rep)
                write_json(root/'status.json',status)
                base=root/region/f'replicate{rep}'; base.mkdir(parents=True,exist_ok=True)
                with (base/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                    start=time.perf_counter()
                    build_pool(folder/'instance.npz',ckpts,settings['pilot_per_component'],base/'pilot.npz',1000+rep*2)
                    build_pool(folder/'instance.npz',ckpts,settings['eval_per_component'],base/'evaluation.npz',1001+rep*2)
                    pool_seconds=time.perf_counter()-start; start=time.perf_counter()
                    result=evaluate_pools(base/'pilot.npz',base/'evaluation.npz',folder/'exact.npz',
                               spec['regions'][region]['eval_betas'],base/'results.csv',
                               settings['mh_steps'],settings['burnin'],2000+rep)
                    result['pool_seconds']=pool_seconds
                    result['estimation_seconds']=time.perf_counter()-start
                    write_json(base/'timing_and_summary.json',{k:v for k,v in result.items() if k not in ['alphas','components']})
                status['results'][region].append({k:v for k,v in result.items() if k not in ['alphas','components']})
                write_json(root/'status.json',status)
        status.update(state='complete',stage='complete',finished_unix=time.time())
    except BaseException:
        status.update(state='failed',error=traceback.format_exc(),finished_unix=time.time())
        raise
    finally:
        write_json(root/'status.json',status)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--experiment',default='runs/instance0'); p.add_argument('--out',default='runs/ensemble_v1')
    run(p.parse_args())
