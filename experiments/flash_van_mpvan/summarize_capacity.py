"""Summarize complete capacity runs with exact distributions and fixed budgets."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wpe_van.physics import WPE,enumerate_delta,exact_thermo
from wpe_van.exact_model import distribution_metrics
from wpe_van.exact_mixture import exact_stratified_variance


def summarize(root='runs/capacity_v1',experiment='runs/instance0'):
    root=Path(root);folder=Path(experiment);out=root/'report';out.mkdir(exist_ok=True)
    status=json.loads((root/'status.json').read_text());plan=json.loads((root/'plan.json').read_text())
    if status['state']!='complete': raise RuntimeError('capacity experiment is not complete')
    ins=WPE.load(folder/'instance.npz');delta=enumerate_delta(ins);betas=plan['anchors']
    report={'plan':plan,'wall_seconds':status['finished_unix']-status['started_unix'],
            'models':[],'groups':{},'refinement':[],'scope':'cold N20 alpha0.05 instance0 only'}
    for m in status['models']:
        metrics=json.loads((Path(m['exact_dir'])/'metrics.json').read_text())
        report['models'].append(dict(m,exact=metrics))
    for width in plan['widths']:
        dest=root/'refinement'/f'width{width}_seed11'
        before=next(m for m in report['models'] if m['width']==width and m['seed']==11)
        after=json.loads((dest/'exact/metrics.json').read_text())
        summary=json.loads((dest/'summary.json').read_text())
        report['refinement'].append({'width':width,'before_max_anchor_relerr':before['max_anchor_relerr'],
                                    'after_max_anchor_relerr':after['max_anchor_relerr'],
                                    'additional_steps':summary['completed_steps'],'seconds':summary['wall_seconds'],
                                    'after_exact':after})
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    fig2,axes2=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    palette=['#2166ac','#67a9cf','#b2182b','#ef8a62']
    representative=[50.,55.,65.,75.,85.,95.,100.]
    for gi,(group,paths) in enumerate(status['groups'].items()):
        width=int(group.split('_')[0][5:]);count=int(group.split('_')[1][5:]);color=palette[gi]
        models=[m for m in status['models'] if m['width']==width and m['seed'] in plan['seeds'][:count]]
        arrays=[np.load(Path(m['exact_dir'])/'logq.npy') for m in models]
        ensemble_anchors=[]
        for k,b in enumerate(betas):
            logmix=logsumexp(np.stack([a[:,k] for a in arrays],axis=1),axis=1)-np.log(count)
            ensemble_anchors.append(distribution_metrics(logmix,delta,ins.e0,ins.n,b))
        qmatrix=np.concatenate(arrays,axis=1);del arrays
        results=[np.genfromtxt(Path(p)/'results.csv',delimiter=',',names=True) for p in paths]
        beta=results[0]['beta'];methods={}
        for method in ['amis_relerr','resampled_relerr','uniform_relerr']:
            errors=np.stack([r[method] for r in results])
            methods[method]={'per_replicate_max':errors.max(axis=1).tolist(),
                             'per_replicate_median':np.median(errors,axis=1).tolist(),
                             'max':float(errors.max()),'median':float(np.median(errors)),
                             'rms':float(np.sqrt(np.mean(errors**2)))}
        errors=np.stack([r['amis_relerr'] for r in results])
        axes[0].plot(beta,np.median(errors,axis=0),color=color,label=f'Width {width}, {count} seeds')
        axes[0].fill_between(beta,errors.min(0),errors.max(0),color=color,alpha=.12)
        axes2[0].plot(betas,[r['vfe_relerr'] for r in ensemble_anchors],'-o',color=color,label=f'Width {width}, {count} seeds')
        # Actual alpha from replicate 0; finite-pilot variation is not included
        # in this conditional variance. Equal counts within each ensemble.
        metadata=json.loads((Path(paths[0])/'results.json').read_text())
        exact_variance=[]
        for b in representative:
            index=int(np.argmin(abs(beta-b)))
            if abs(beta[index]-b)>1e-9: raise AssertionError('diagnostic beta not in result grid')
            target=exact_thermo(delta,ins.e0,ins.n,b)
            logp=-b*delta-logsumexp(-b*delta)
            row={'beta':b}
            for label,alpha in [('adaptive_rep0',metadata['alphas'][index]),('uniform',np.ones(qmatrix.shape[1])/qmatrix.shape[1])]:
                m=exact_stratified_variance(qmatrix,logp,alpha,np.full(qmatrix.shape[1],90000//qmatrix.shape[1]))
                m['relative_F_se_delta_method']=np.sqrt(m['relative_Z_variance'])/(b*abs(target['F']))
                row[label]=m
            exact_variance.append(row)
        axes[1].plot(representative,[r['adaptive_rep0']['relative_F_se_delta_method'] for r in exact_variance],'-o',color=color,label=f'Width {width}, {count} seeds')
        report['groups'][group]={'width':width,'seeds':count,'methods':methods,
                                 'ensemble_anchor_exact':ensemble_anchors,'exact_conditional_variance':exact_variance,
                                 'max_ensemble_anchor_relerr':max(r['vfe_relerr'] for r in ensemble_anchors)}
        table=np.column_stack([beta,*[r['amis_relerr'] for r in results],*[r['resampled_relerr'] for r in results]])
        np.savetxt(out/f'{group}.csv',table,delimiter=',',header='beta,amis_rep0,amis_rep1,amis_rep2,resampled_rep0,resampled_rep1,resampled_rep2',comments='')
        print(json.dumps({'group':group,'methods':methods,'max_ensemble_anchor_relerr':report['groups'][group]['max_ensemble_anchor_relerr']}),flush=True)
        del qmatrix
    for width,color in [(128,'#2166ac'),(256,'#b2182b')]:
        rows=[m for m in report['models'] if m['width']==width]
        axes2[1].scatter([m['seed'] for m in rows],[m['max_anchor_relerr'] for m in rows],color=color,label=f'Width {width}, before')
        ref=next(r for r in report['refinement'] if r['width']==width)
        axes2[1].scatter([11],[ref['after_max_anchor_relerr']],marker='*',s=150,facecolors='none',edgecolors=color,label=f'Width {width}, +4000 steps')
    # Diagnostic only: if every anchor network learned its Boltzmann target
    # perfectly, the across-anchor mixture would still have sampling variance.
    # This is a reference, not a universal lower bound over all proposals.
    oracle=np.column_stack([-b*delta-logsumexp(-b*delta) for b in betas])
    oracle_rows=[]
    for b in representative:
        target=exact_thermo(delta,ins.e0,ins.n,b)
        m=exact_stratified_variance(oracle,-b*delta-logsumexp(-b*delta),np.ones(len(betas))/len(betas),np.full(len(betas),90000//len(betas)))
        oracle_rows.append({'beta':b,'relative_F_se_delta_method':float(np.sqrt(m['relative_Z_variance'])/(b*abs(target['F'])))})
    report['perfect_anchor_uniform_reference']=oracle_rows
    axes[1].plot(representative,[r['relative_F_se_delta_method'] for r in oracle_rows],'k--',label='Perfect anchors, uniform mixture')
    for ax in [*axes,*axes2]: ax.set_yscale('log');ax.legend(fontsize=8)
    axes[0].set(title='AMIS errors: median and range of 3 pools',xlabel=r'$\beta$',ylabel='Relative free-energy error')
    axes[1].set(title='Predicted sampling SE: 90,000 draws',xlabel=r'$\beta$',ylabel='Predicted relative F standard error')
    axes2[0].set(title='Exact anchor VFE of equal-seed mixture',xlabel=r'$\beta$',ylabel='Relative variational free-energy gap')
    axes2[1].set(title='Individual networks and refinement probe',xlabel='Training seed',ylabel='Max exact anchor VFE relative gap')
    fig.savefig(out/'capacity_generalization.png',dpi=180);fig2.savefig(out/'capacity_anchors.png',dpi=180);plt.close('all')
    (out/'capacity_results.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/capacity_v1');p.add_argument('--experiment',default='runs/instance0')
    a=p.parse_args();summarize(a.run,a.experiment)
