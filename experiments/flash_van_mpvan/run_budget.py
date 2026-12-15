"""Nested sample-budget comparison using the fixed width-128 cold ensembles.

The same trained checkpoints are used at every budget. A maximum pilot and
evaluation pool is generated once per replicate; lower budgets use the first
per-component draws, so the comparison is paired rather than selecting a
favorable run. Total evaluation budgets are 90k, 180k, 360k and 900k.
"""
import argparse,contextlib,json,time,traceback
from pathlib import Path
import numpy as np
from wpe_van.estimation import build_pool,evaluate_pools,validate_pool

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def subset_pool(path,out,total_per_component):
    from wpe_van.estimation import load_pool
    p=load_pool(path);k=p['logq'].shape[1];counts=np.bincount(p['source'].astype(int),minlength=k)
    if np.any(counts<total_per_component):raise ValueError('maximum pool is too small')
    ids=np.concatenate([np.flatnonzero(p['source']==j)[:total_per_component] for j in range(k)])
    q={key:value[ids] if isinstance(value,np.ndarray) and value.ndim>0 and len(value)==len(p['source']) else value for key,value in p.items()}
    q['seed']=np.array(int(p['seed'])+100000+total_per_component)
    q['source']=np.repeat(np.arange(k,dtype=np.int32),total_per_component)
    validate_pool(q);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);np.savez(out,**q)

def run(out='runs/budget_v1',experiment='runs/instance0'):
    root=Path(out);root.mkdir(parents=True,exist_ok=True);folder=Path(experiment)
    seeds=[11,23,37,53,71,89];budgets=[90000,180000,360000,900000];reps=3
    spec=json.loads((folder/'experiment.json').read_text());status={'state':'running','started_unix':time.time(),'groups':{}}
    plan={'width':128,'groups':{'seeds3':seeds[:3],'seeds6':seeds},'budgets':budgets,'replicates':reps,
          'max_eval_total':max(budgets),'max_pilot_total':180000,'mh_steps':50000,'burnin':2000,
          'same_checkpoints_all_budgets':True,'nested_per_component_draws':True}
    if (root/'plan.json').exists() and json.loads((root/'plan.json').read_text())!=plan:raise ValueError('budget plan mismatch')
    save(root/'plan.json',plan);save(root/'status.json',status)
    try:
        for group,group_seeds in plan['groups'].items():
            # The original three checkpoints predate capacity_v1; its added
            # width-128 seeds were exact-state audited in that run.
            checkpoints=[str(
                Path('runs/ensemble_v1/cold')/f'seed{s}'/'final.pt'
                if s in seeds[:3] else Path('runs/capacity_v1/models')/f'width128_seed{s}'/'final.pt'
            ) for s in group_seeds]
            for rep in range(reps):
                base=root/group/f'replicate{rep}';base.mkdir(parents=True,exist_ok=True)
                pilot=base/'pilot_max.npz';ev=base/'evaluation_max.npz'
                status.update(activity='building_max_pool',group=group,replicate=rep);save(root/'status.json',status)
                if not pilot.exists():build_pool(folder/'instance.npz',checkpoints,plan['max_pilot_total']//(len(group_seeds)*6),pilot,5000+2*rep)
                if not ev.exists():build_pool(folder/'instance.npz',checkpoints,plan['max_eval_total']//(len(group_seeds)*6),ev,6000+2*rep)
                for budget in budgets:
                    bdir=base/f'budget{budget}';bdir.mkdir(exist_ok=True)
                    if (bdir/'results.csv').exists():continue
                    per_pilot=plan['max_pilot_total']//(len(group_seeds)*6)
                    per_eval=budget//(len(group_seeds)*6)
                    pp=bdir/'pilot.npz';ee=bdir/'evaluation.npz'
                    if not pp.exists():subset_pool(pilot,pp,per_pilot)
                    if not ee.exists():subset_pool(ev,ee,per_eval)
                    with (bdir/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                        info=evaluate_pools(pp,ee,folder/'exact.npz',spec['regions']['cold']['eval_betas'],bdir/'results.csv',plan['mh_steps'],plan['burnin'],7000+rep)
                    save(bdir/'summary.json',dict(info,budget=budget,group=group,replicate=rep))
                status.setdefault('completed',[]).append({'group':group,'replicate':rep});save(root/'status.json',status)
        status.update(state='complete',activity='complete',finished_unix=time.time())
    except BaseException:
        status.update(state='failed',error=traceback.format_exc(),finished_unix=time.time());raise
    finally:save(root/'status.json',status)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/budget_v1');p.add_argument('--experiment',default='runs/instance0')
    a=p.parse_args();run(a.out,a.experiment)
