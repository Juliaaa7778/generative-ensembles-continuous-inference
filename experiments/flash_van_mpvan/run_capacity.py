"""Two-layer cold WPE width/seed comparison, preserving ensemble_v1.

Same anchors and training/stopping recipe; 3/6-seed evaluations have equal
pilot (36000) and evaluation (90000) sample budgets. Exact enumeration audits
the learned distributions without providing training samples or gradients.
"""
import argparse,contextlib,json,os,time,traceback,hashlib
from pathlib import Path
from wpe_van.model import ModelConfig
from wpe_van.training import TrainConfig,train,configure_torch
from wpe_van.exact_model import audit_checkpoint
from wpe_van.estimation import build_pool,evaluate_pools


def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)


def run(out='runs/capacity_v1',experiment='runs/instance0',stage='all'):
    configure_torch();root=Path(out);root.mkdir(parents=True,exist_ok=True)
    folder=Path(experiment);spec=json.loads((folder/'experiment.json').read_text())
    seeds=[11,23,37,53,71,89];betas=spec['regions']['cold']['betas']
    plan={'widths':[128,256],'seeds':seeds,'layers':2,'anchors':betas,
          'instance_hash':spec['instance_hash'],'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
          'train_recipe':'same as first-run cold: max8000 anneal2000 batch256 patience6 min_post2500',
          'anchor_working_threshold':1e-5,'pilot_total':36000,'evaluation_total':90000,
          'pool_replicates':3,'mh_steps':50000,'burnin':2000,
          'refinement_probe':'seed11 at both widths: 4000 extra updates, batch512/anchor, LR1e-4 to1e-5, fresh Adam',
          'selection':'base final checkpoints; refinement probes are separate, not selected by test errors'}
    if (root/'plan.json').exists():
        if json.loads((root/'plan.json').read_text())!=plan: raise ValueError('existing comparison plan differs')
    else: save(root/'plan.json',plan)
    status={'state':'running','started_unix':time.time(),'stage':stage,'models':[],'groups':{}}
    save(root/'status.json',status)
    try:
        for width in plan['widths']:
            for seed in seeds:
                key=f'width{width}_seed{seed}'
                source=Path('runs/ensemble_v1/cold')/f'seed{seed}' if width==128 and seed in seeds[:3] else root/'models'/key
                checkpoint=source/'final.pt'
                status.update(current_model=key,activity='training');save(root/'status.json',status)
                if not checkpoint.exists():
                    if stage=='evaluate': raise FileNotFoundError(checkpoint)
                    source.mkdir(parents=True,exist_ok=True)
                    mc=ModelConfig(n=spec['n'],beta_bins=len(betas),token_dim=width//4,pos_dim=3*width//4,layers=2,heads=4,z2=True)
                    tc=TrainConfig(steps=8000,anneal_steps=2000,start_beta=.25,batch_per_anchor=256,
                                   eval_every=500,eval_samples=8192,patience=6,min_post_anneal=2500,seed=seed)
                    with (source/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                        train(folder/'instance.npz',betas,source,mc,tc)
                dest=root/'exact'/key
                status.update(activity='exact_anchor_audit');save(root/'status.json',status)
                if not (dest/'metrics.json').exists():
                    with (root/f'{key}_exact.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                        audit_checkpoint(checkpoint,folder/'instance.npz',dest)
                metrics=json.loads((dest/'metrics.json').read_text())
                summary=json.loads((source/'summary.json').read_text())
                row={'width':width,'seed':seed,'checkpoint':str(checkpoint),'exact_dir':str(dest),
                     'max_anchor_relerr':metrics['max_anchor_relerr'],'parameters':metrics['parameters'],
                     'training_steps':summary['completed_steps'],'training_seconds':summary['wall_seconds'],
                     'reused':width==128 and seed in seeds[:3]}
                status['models'].append(row);save(root/'status.json',status)
        if stage=='train':
            status.update(state='trained',activity='training_and_exact_audits_finished');return
        # A declared threshold protects the premise that anchor accuracy is
        # already high. Failing a gate is reported, not silently selected away.
        if max(m['max_anchor_relerr'] for m in status['models'])>plan['anchor_working_threshold']:
            status.update(state='anchor_gate_failed',activity='review_anchor_accuracy');return
        for width in plan['widths']:
            for count in [3,6]:
                group=f'width{width}_seeds{count}';status['groups'][group]=[]
                ckpts=[m['checkpoint'] for m in status['models'] if m['width']==width and m['seed'] in seeds[:count]]
                for rep in range(3):
                    base=Path('runs/ensemble_v1/cold')/f'replicate{rep}' if width==128 and count==3 else root/'groups'/group/f'replicate{rep}'
                    status.update(activity='pool_and_estimation',group=group,replicate=rep);save(root/'status.json',status)
                    if not (base/'results.csv').exists():
                        base.mkdir(parents=True,exist_ok=True)
                        with (base/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                            for kind,amount,seed in [('pilot',36000//(count*len(betas)),1000+2*rep),('evaluation',90000//(count*len(betas)),1001+2*rep)]:
                                if not (base/f'{kind}.npz').exists():
                                    build_pool(folder/'instance.npz',ckpts,amount,base/f'{kind}.npz',seed)
                            evaluate_pools(base/'pilot.npz',base/'evaluation.npz',folder/'exact.npz',
                                           spec['regions']['cold']['eval_betas'],base/'results.csv',50000,2000,2000+rep)
                    status['groups'][group].append(str(base));save(root/'status.json',status)
        for width in plan['widths']:
            key=f'width{width}_seed11';parent=next(m['checkpoint'] for m in status['models'] if m['width']==width and m['seed']==11)
            dest=root/'refinement'/key;dest.mkdir(parents=True,exist_ok=True)
            status.update(activity='refinement_probe',current_model=key);save(root/'status.json',status)
            if not (dest/'final.pt').exists():
                mc=ModelConfig(n=spec['n'],beta_bins=len(betas),token_dim=width//4,pos_dim=3*width//4,layers=2,heads=4,z2=True)
                tc=TrainConfig(steps=4000,anneal_steps=0,batch_per_anchor=512,lr=1e-4,min_lr=1e-5,
                               eval_every=500,eval_samples=8192,early_stop=False,seed=100011)
                with (dest/'console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                    train(folder/'instance.npz',betas,dest,mc,tc,initial_checkpoint=parent)
            if not (dest/'exact/metrics.json').exists():
                with (dest/'exact_console.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log):
                    audit_checkpoint(dest/'final.pt',folder/'instance.npz',dest/'exact')
        status.update(state='complete',activity='complete')
    except BaseException:
        status.update(state='failed',error=traceback.format_exc());raise
    finally:
        status['finished_unix']=time.time();save(root/'status.json',status)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/capacity_v1')
    p.add_argument('--experiment',default='runs/instance0');p.add_argument('--stage',choices=['all','train','evaluate'],default='all')
    a=p.parse_args();run(a.out,a.experiment,a.stage)
