from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, LogFormatterMathtext

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'outputs/figures/WPE_single360k_data'
OUT=ROOT/'outputs/figures'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
    'axes.linewidth':.65,'lines.linewidth':1.2,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':True,'axes.spines.right':True})
green,gray='#2CA02C','#666666'
fig,axes=plt.subplots(1,2,figsize=(7.05,2.85))
fig.subplots_adjust(left=.085,right=.982,bottom=.165,top=.925,wspace=.32)
summaries={}
for letter,region,ax in zip('ab',['warm','cold'],axes):
    d=np.load(DATA/region/'full_bootstrap.npz')
    beta,exact,values=d['beta'],d['exact'],d['main']
    np.testing.assert_allclose(d['error'],abs(values[:,0]-exact)/abs(exact),rtol=0,atol=0)
    np.testing.assert_allclose(d['error_ci'],np.quantile(abs(d['replicates'][:,:,0]-exact)/abs(exact),[.025,.975],axis=0))
    np.testing.assert_allclose(d['f_ci'],np.quantile(d['replicates'][:,:,0],[.025,.975],axis=0))
    assert d['replicates'].shape==(200,len(beta),2)
    assert np.isfinite(d['replicates']).all()
    ax.text(-.14,1.075,letter,transform=ax.transAxes,fontsize=9,fontweight='bold',va='top')
    ax.tick_params(direction='out',width=.65,length=3,pad=2)
    ax.plot(beta,exact,color=gray,lw=1.9,zorder=2)
    ax.fill_between(beta,*d['f_ci'],color=green,alpha=.18,lw=0,zorder=3)
    ax.plot(beta,values[:,0],color=green,lw=1.15,ls=(0,(4,2)),zorder=4)
    ax.set(xlabel=r'$\beta$',ylabel=r'$f(\beta)$')
    if region=='warm':
        ax.set(xlim=(.25,2),ylim=(-2.90,-.18))
        ax.set_xticks([.25,.5,1,1.5,2]);ax.set_yticks([-2.5,-2,-1.5,-1,-.5])
    else:
        ax.set(xlim=(50,100),ylim=(-.0315,-.0244))
        ax.set_xticks([50,60,70,80,90,100]);ax.set_yticks([-.031,-.029,-.027,-.025])
    ax.legend(handles=[Line2D([],[],color=gray,lw=1.9,label='Exact reference'),
        Line2D([],[],color=green,lw=1.15,ls=(0,(4,2)),label='MH-AMIS'),
        Patch(facecolor=green,alpha=.18,label='95% bootstrap CI')],loc='upper left',
        bbox_to_anchor=(.035,.995),frameon=False,handlelength=2.4,labelspacing=.35,borderaxespad=0)
    inset=ax.inset_axes([.51,.105,.455,.42])
    inset.fill_between(beta,*d['error_ci'],color=green,alpha=.18,lw=0)
    inset.plot(beta,d['error'],color=green,lw=.85)
    minval=min(d['error'].min(),d['error_ci'].min())
    maxval=max(d['error'].max(),d['error_ci'].max())
    low=10.**np.floor(np.log10(minval))
    high=10.**np.ceil(np.log10(maxval))
    inset.set(yscale='log',xlim=ax.get_xlim(),ylim=(low,high),ylabel='Rel. Err.')
    inset.set_xticks([.5,1,1.5,2] if region=='warm' else [50,75,100])
    # Sparse decade labels keep the small inset readable while showing all values.
    decades=np.arange(int(np.log10(low)),int(np.log10(high))+1)
    inset.set_yticks(10.**decades[::2] if len(decades)>5 else 10.**decades)
    inset.yaxis.set_major_formatter(LogFormatterMathtext())
    inset.minorticks_off()
    inset.tick_params(labelsize=6,width=.55,length=2,pad=1.5)
    inset.yaxis.label.set_fontsize(6.5);inset.yaxis.labelpad=2
    for spine in inset.spines.values():spine.set_linewidth(.55)
    summaries[region]={'min_relerr':float(d['error'].min()),'median_relerr':float(np.median(d['error'])),
        'max_relerr':float(d['error'].max()),'max_error_bootstrap_upper':float(d['error_ci'][1].max()),
        'inset_ylim':[low,high],'n_beta':len(beta),'all_values_visible':True,
        'mean_ess_fraction':float(values[:,1].mean()),'min_ess_fraction':float(values[:,1].min())}
fig.savefig(OUT/'WPE_single360k_candidate_v2.pdf')
fig.savefig(OUT/'WPE_single360k_candidate_v2.png',dpi=240)
plt.close(fig)
(DATA/'figure_summary.json').write_text(json.dumps(summaries,indent=2))
print(json.dumps(summaries,indent=2))
