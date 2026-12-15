"""Complete six-seed warm data for the requested Fig.6-style plots.
Reuses the original three warm models unchanged, trains only 53/71/89.
"""
import contextlib, json, time, traceback
from pathlib import Path
import numpy as np
from wpe_van.model import ModelConfig
from wpe_van.training import TrainConfig, train, configure_torch
from wpe_van.exact_model import audit_checkpoint
from wpe_van.estimation import build_pool, evaluate_pools, load_pool
from wpe_van.physics import WPE
from run_experiment import write_json


def main():
    configure_torch()
    root=Path('runs/warm_six_v1'); root.mkdir(exist_ok=True)
    if (root/'status.json').exists():
        raise FileExistsError('Use a new run directory; do not overwrite this experiment')
    folder=Path('runs/instance0')
    config=json.loads(Path('runs/ensemble_v1/warm/seed11/config.json').read_text())
    spec=json.loads((folder/'experiment.json').read_text())
    seeds=[11,23,37,53,71,89]
    checkpoints=[Path('runs/ensemble_v1/warm')/f'seed{s}'/'final.pt' for s in seeds[:3]]
    plan={'seeds':seeds,'pilot_total':180000,'evaluation_total':900000,'repeats':3,
          'mh_steps':50000,'burnin':2000,'model':config['model'],
          'train_template':config['train'],'betas':config['betas'],
          'eval_betas':spec['regions']['warm']['eval_betas'],
          'instance_hash':config['instance_hash'],'checkpoint':'final.pt'}
    write_json(root/'plan.json',plan)
    status={'state':'running','started_unix':time.time(),'models':[],'evaluations':[]}
    try:
        for seed in seeds[3:]:
            status.update(stage='training',seed=seed);write_json(root/'status.json',status)
            dest=root/f'seed{seed}';dest.mkdir()
            tc=dict(config['train'],seed=seed)
            with (dest/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                train(folder/'instance.npz',config['betas'],dest,ModelConfig(**config['model']),TrainConfig(**tc))
            checkpoints.append(dest/'final.pt')
        for seed,path in zip(seeds,checkpoints):
            status.update(stage='exact_anchor_audit',seed=seed);write_json(root/'status.json',status)
            with (root/f'audit_seed{seed}.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                info=audit_checkpoint(path,folder/'instance.npz',root/'exact'/f'seed{seed}')
            status['models'].append(info)
        ins=WPE.load(folder/'instance.npz');k=len(seeds)*len(config['betas'])
        assert plan['evaluation_total']%k==plan['pilot_total']%k==0
        for rep in range(plan['repeats']):
            dest=root/f'replicate{rep}';dest.mkdir()
            status.update(stage='pool_and_evaluation',replicate=rep);write_json(root/'status.json',status)
            with (dest/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                build_pool(folder/'instance.npz',checkpoints,plan['pilot_total']//k,dest/'pilot.npz',8100+2*rep)
                build_pool(folder/'instance.npz',checkpoints,plan['evaluation_total']//k,dest/'evaluation.npz',8101+2*rep)
                result=evaluate_pools(dest/'pilot.npz',dest/'evaluation.npz',folder/'exact.npz',plan['eval_betas'],dest/'results.csv',plan['mh_steps'],plan['burnin'],8200+rep)
            ev=load_pool(dest/'evaluation.npz');pilot=load_pool(dest/'pilot.npz')
            assert len(ev['energy'])==900000 and len(pilot['energy'])==180000
            assert np.all(np.bincount(ev['source'])==900000//k)
            assert np.all(np.bincount(pilot['source'])==180000//k)
            assert np.max(abs(ins.energy(ev['bits'])-ev['energy']))<1e-12
            rows=np.genfromtxt(dest/'results.csv',delimiter=',',names=True)
            assert len(rows)==len(plan['eval_betas'])
            assert all(np.isfinite(rows[n]).all() for n in rows.dtype.names)
            status['evaluations'].append({'repeat':rep,'max_relerr':result['max_relerr'],'audit_passed':True})
        status.update(state='complete',stage='complete',finished_unix=time.time())
    except BaseException:
        status.update(state='failed',error=traceback.format_exc());raise
    finally:
        write_json(root/'status.json',status)

if __name__=='__main__': main()
