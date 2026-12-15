"""Fig.6b-style relative free-energy error figures from six-seed ensembles.
Plot pointwise median absolute relative error across three independent pools,
with the min/max range; never select a favorable pool or smooth the curves.
"""
import argparse, hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MultipleLocator
import numpy as np

COLOR='#ff8c00'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_region(paths, region):
    rows=[];meta=[]
    for path in paths:
        a=np.genfromtxt(path,delimiter=',',names=True)
        m=json.loads(path.with_suffix('.json').read_text())
        assert len(set(int(c[0]) for c in m['components']))==6, 'not a six-network ensemble'
        assert m['independent_pilot']
        assert all(np.isfinite(a[n]).all() for n in a.dtype.names)
        assert np.all(a['n_eval_samples']==900000)
        assert np.all(a['exact_F']!=0)
        np.testing.assert_allclose(a['amis_relerr'],abs(a['amis_F']-a['exact_F'])/abs(a['exact_F']),atol=1e-15,rtol=1e-10)
        if rows:
            np.testing.assert_array_equal(a['beta'],rows[0]['beta'])
            np.testing.assert_array_equal(a['exact_F'],rows[0]['exact_F'])
        rows.append(a);meta.append(m)
    assert len({m['eval_seed'] for m in meta})==3
    assert len({m['instance_hash'] for m in meta})==1
    assert len({m['proposal_hash'] for m in meta})==1
    low,high=(.25,2.) if region=='warm' else (50.,100.)
    assert rows[0]['beta'][0]==low and rows[0]['beta'][-1]==high
    errors=np.stack([a['amis_relerr'] for a in rows],axis=1)
    return {'beta':rows[0]['beta'],'errors':errors,'median':np.median(errors,axis=1),
            'low':errors.min(axis=1),'high':errors.max(axis=1),
            'instance_hash':meta[0]['instance_hash'],
            'inputs':[{'path':str(p.resolve()),'sha256':digest(p)} for p in paths]}

def style(ax,data,region,inset=False):
    beta=data['beta']
    ax.fill_between(beta,data['low'],data['high'],color=COLOR,alpha=.16,linewidth=0,zorder=1)
    ax.plot(beta,data['median'],color=COLOR,lw=1.4 if inset else 2.0,zorder=2,
            label='Flash VAN + AMIS (6 seeds)')
    ax.set_xlim(beta[0]-(beta[-1]-beta[0])*.025,beta[-1]+(beta[-1]-beta[0])*.025)
    ax.set_ylim(0,data['high'].max()*1.12)
    ax.set_xlabel(r'$\beta$',fontsize=10 if inset else 15,labelpad=1 if inset else 3)
    ax.set_ylabel('Rel. Err.',fontsize=10 if inset else 15,labelpad=2 if inset else 4)
    if region=='warm':
        ax.set_xticks(np.arange(.25,2.01,.25))
        ax.set_xticklabels(['0.25','0.50','0.75','1.00','1.25','1.50','1.75','2.00'])
    else: ax.xaxis.set_major_locator(MultipleLocator(10))
    fmt=ScalarFormatter(useMathText=False);fmt.set_powerlimits((0,0));fmt.set_useOffset(False)
    ax.yaxis.set_major_formatter(fmt)
    ax.tick_params(labelsize=8 if inset else 11,width=.6,length=2.5 if inset else 3.5)
    ax.yaxis.get_offset_text().set_fontsize(8 if inset else 11)
    ax.grid(True,ls=':',lw=.65 if not inset else .45,color='#cccccc',alpha=.75)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_linewidth(.7);spine.set_color('#555555')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='figures/mpvan_style_six_seeds_v1')
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    assert json.loads(Path('runs/warm_six_v1/status.json').read_text())['state']=='complete'
    assert json.loads(Path('runs/budget_v1/status.json').read_text())['state']=='complete'
    warm=load_region([Path(f'runs/warm_six_v1/replicate{r}/results.csv') for r in range(3)],'warm')
    cold=load_region([Path(f'runs/budget_v1/seeds6/replicate{r}/budget900000/results.csv') for r in range(3)],'cold')
    assert warm['instance_hash']==cold['instance_hash']
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
                         'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    manifest={'reference_style':'MPVAN, Communications Physics 7, 236 (2024), Fig. 6b',
              'doi':'10.1038/s42005-024-01711-9','statistic':'pointwise median of absolute relative F error',
              'band':'min-max over 3 independent pilot/evaluation pools, not a confidence interval',
              'estimator':'stratified AMIS; not direct neural variational free energy',
              'pilot_samples':180000,'evaluation_samples':900000,'training_seeds':[11,23,37,53,71,89],
              'regions':{},'outputs':[]}
    for name,d in [('warm',warm),('cold',cold)]:
        manifest['regions'][name]={k:d[k] for k in ['instance_hash','inputs']}
        manifest['regions'][name]['per_pool_max_error']=d['errors'].max(0).tolist()
        table=np.column_stack([d['beta'],d['errors'],d['median'],d['low'],d['high']])
        np.savetxt(out/f'{name}_six_seeds_plot_data.csv',table,delimiter=',',comments='',
                   header='beta,relerr_pool0,relerr_pool1,relerr_pool2,median,min,max')
    for name,data,region in [('warm',warm,'warm'),('cold',cold,'cold'),('cold_with_warm_inset',cold,'cold')]:
        fig,ax=plt.subplots(figsize=(5.6,4.2));fig.subplots_adjust(left=.155,right=.975,bottom=.145,top=.93)
        style(ax,data,region)
        ax.legend(loc='upper right',fontsize=10,
                  frameon=True,framealpha=.95,edgecolor='#cccccc',handlelength=2.6)
        if name=='cold_with_warm_inset':
            # Same left-side inset idea as Fig.6b, raised into vacant space to
            # avoid covering our cold-region median curve or uncertainty band.
            ia=ax.inset_axes([.18,.47,.49,.41]);style(ia,warm,'warm',True)
        stem=out/f'relerr_{name}_six_seeds'
        fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=200)
        plt.close(fig)
        manifest['outputs'].append(stem.with_suffix('.pdf').name)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
