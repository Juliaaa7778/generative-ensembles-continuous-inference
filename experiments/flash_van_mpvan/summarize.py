"""Collect observed results and render figures; never invent missing runs."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wpe_van.physics import exact_thermo


def summarize(run_dir,experiment,out):
    root=Path(run_dir); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    status=json.loads((root/'status.json').read_text())
    if status['state']!='complete': raise RuntimeError('experiment has not completed')
    setup=json.loads((root/'settings.json').read_text())
    spec=json.loads((Path(experiment)/'experiment.json').read_text())
    exact=np.load(Path(experiment)/'exact.npz')
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'figure.dpi':150})
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    fig2,axes2=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    report={'instance_hash':setup['instance_hash'],'instance_seed':spec['instance_seed'],
            'n':spec['n'],'alpha':spec['alpha'],'gpu':setup['gpu'],
            'wall_seconds':status['finished_unix']-status['started_unix'],
            'models':status['completed_models'],'regions':{},
            'scope':'One new standard WPE instance; three model seeds combined; three independent pool repeats per fixed ensemble; no MPVAN or KL comparison.'}
    colors={'amis_relerr':'#0969a2','resampled_relerr':'#db7d1d','uniform_relerr':'#777777'}
    labels={'amis_relerr':'MH-AMIS, stratified','resampled_relerr':'MH-AMIS, resampled','uniform_relerr':'Uniform MIS'}
    for ax,ax2,region in zip(axes,axes2,['warm','cold']):
        reps=sorted((root/region).glob('replicate*/results.csv'))
        arrays=[np.genfromtxt(p,delimiter=',',names=True) for p in reps]
        beta=arrays[0]['beta']
        summary={'betas':spec['regions'][region]['betas'],'delta_s':spec['regions'][region]['delta_s'],
                 'n_eval_betas':len(beta),'n_pool_replicates':len(arrays),'methods':{}}
        for key in colors:
            values=np.stack([a[key] for a in arrays])
            summary['methods'][key]={'per_replicate_max':np.max(values,axis=1).tolist(),
                  'per_replicate_median':np.median(values,axis=1).tolist(),
                  'max_across_grid_and_replicates':float(values.max()),
                  'median_across_grid_and_replicates':float(np.median(values))}
            ax.plot(beta,np.maximum(np.median(values,axis=0),1e-12),color=colors[key],label=labels[key],lw=1.4)
            ax.fill_between(beta,np.maximum(values.min(0),1e-12),np.maximum(values.max(0),1e-12),color=colors[key],alpha=.14)
        for b in summary['betas']: ax.axvline(b,color='#666666',lw=.6,alpha=.25,ls=':')
        ax.set_yscale('log'); ax.set_xlabel(r'$\beta$'); ax.set_ylabel('Relative free-energy error')
        ax.set_title(f'{region.capitalize()}: N=20, alpha=0.05'); ax.legend(fontsize=8)
        csv_columns=['beta','exact_F','amis_F_mean','amis_F_between_pool_sd','relerr_of_mean_F',
                     'median_individual_relerr','max_individual_relerr']
        f=np.stack([a['amis_F'] for a in arrays]); reference=arrays[0]['exact_F']
        err=np.stack([a['amis_relerr'] for a in arrays])
        table=np.column_stack([beta,reference,f.mean(0),f.std(0,ddof=1),
                               np.abs(f.mean(0)-reference)/np.abs(reference),np.median(err,0),err.max(0)])
        np.savetxt(out/f'{region}_combined.csv',table,delimiter=',',header=','.join(csv_columns),comments='')
        summary['max_relerr_of_mean_F']=float(table[:,4].max())
        for seed in setup['seeds']:
            history=[json.loads(line) for line in (root/region/f'seed{seed}'/'history.jsonl').read_text().splitlines()]
            records=[r for r in history if r['kind']=='eval' and r['final_temperature']]
            xs=[]; ys=[]
            for r in records:
                errors=[]
                for a in r['anchors']:
                    target=exact_thermo(exact['delta'],float(exact['e0']),int(exact['n']),a['beta'])['f']
                    errors.append(abs(a['f_vfe']-target)/abs(target))
                xs.append(r['step']); ys.append(max(errors))
            ax2.plot(xs,np.maximum(ys,1e-12),marker='o',ms=3,label=f'Seed {seed}')
        ax2.set_yscale('log'); ax2.set_xlabel('Training updates')
        ax2.set_ylabel('Max anchor VFE relative error (sample estimate)')
        ax2.set_title(region.capitalize()+' training after annealing'); ax2.legend(fontsize=8)
        report['regions'][region]=summary
    fig.savefig(out/'free_energy_errors.png',dpi=180)
    fig2.savefig(out/'training_curves.png',dpi=180)
    plt.close('all')
    (out/'measured_results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',default='runs/ensemble_v1'); p.add_argument('--experiment',default='runs/instance0'); p.add_argument('--out',default='runs/ensemble_v1/report')
    a=p.parse_args(); summarize(a.run,a.experiment,a.out)
