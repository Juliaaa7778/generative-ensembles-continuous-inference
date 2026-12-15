from pathlib import Path
import argparse
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, LogFormatterMathtext

ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,default=ROOT/'outputs/figures/KCM_MLP6000_data')
parser.add_argument('--preview',action='store_true')
parser.add_argument('--ess-data',type=Path,default=ROOT/'outputs/figures/KCM_MLP6000_data/ess_mean_bootstrap.npz')
args=parser.parse_args()
DATA=args.data
OUT=ROOT/'work/figure_review/kcm_neural_refined' if args.preview else ROOT/'outputs/figures'
boot=np.load(DATA/'full_bootstrap.npz')
table=np.loadtxt(DATA/'main_results.txt')
s,exact=boot['s'],boot['exact']
main=boot['main']
np.testing.assert_allclose(table[:,0],s)
np.testing.assert_allclose(table[:,2],main[:,0,0])
np.testing.assert_allclose(table[:,6],main[:,0,1])
np.testing.assert_allclose(boot['ess_ci'],np.quantile(boot['replicates'][:,:,:,1],[.025,.975],axis=0))
np.testing.assert_allclose(boot['error_ci'],np.quantile(
    abs(boot['replicates'][:,:,:,0]-exact[None,:,None])/boot['scale'],[.025,.975],axis=0))

plt.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
    'legend.fontsize':7,'axes.linewidth':.65,'lines.linewidth':1.2,
    'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':True,'axes.spines.right':True})
green,gray='#2CA02C','#666666'
fig,axes=plt.subplots(1,2,figsize=(7.05,2.85))
fig.subplots_adjust(left=.085,right=.982,bottom=.165,top=.925,wspace=.32)
for letter,ax in zip('ab',axes):
    ax.text(-.14,1.075,letter,transform=ax.transAxes,fontsize=9,fontweight='bold',va='top')
    ax.tick_params(direction='out',width=.65,length=3,pad=2)
    ax.set(xlabel=r'$s$',xlim=(-1.05,1.55))
    ax.set_xticks([-1,-.5,0,.5,1,1.5])

ax=axes[0]
ax.plot(s,exact,color=gray,lw=1.9,zorder=2)
ax.fill_between(s,*boot['theta_ci'][:,:,0],color=green,alpha=.18,lw=0,zorder=3)
ax.plot(s,main[:,0,0],color=green,lw=1.15,ls=(0,(4,2)),zorder=4)
ax.set(ylabel=r'$\theta_t(s)$',ylim=(-1.4,15.6))
ax.set_yticks([0,5,10,15])
ax.legend(handles=[Line2D([],[],color=gray,lw=1.9,label='Exact reference'),
                   Line2D([],[],color=green,lw=1.15,ls=(0,(4,2)),label='MH-AMIS'),
                   Patch(facecolor=green,alpha=.18,label='95% bootstrap CI')],
          loc='lower left',bbox_to_anchor=(.53,.12),frameon=False,
          handlelength=2.4,labelspacing=.35,borderaxespad=0)
inset=ax.inset_axes([.46,.43,.505,.44])
error=abs(main[:,0,0]-exact)/boot['scale']
inset.fill_between(s,*boot['error_ci'][:,:,0],color=green,alpha=.18,lw=0)
inset.plot(s,error,color=green,lw=.85)
inset.set(yscale='log',xlim=(-1.05,1.55),ylabel='Normalized error')
lo=np.min(boot['error_ci'][:,:,0])
hi=np.max(boot['error_ci'][:,:,0])
inset.set_ylim(10.**np.floor(np.log10(min(lo,error.min()))),10.**np.ceil(np.log10(max(hi,error.max()))))
inset.set_xticks([-1,0,1])
inset.yaxis.set_major_locator(LogLocator(base=10))
inset.yaxis.set_major_formatter(LogFormatterMathtext())
inset.minorticks_off()
inset.tick_params(labelsize=6,width=.55,length=2,pad=1.5)
inset.yaxis.label.set_fontsize(6.5)
inset.yaxis.labelpad=2
for spine in inset.spines.values():spine.set_linewidth(.55)

ax=axes[1]
ess_data=np.load(args.ess_data)
ess_s=ess_data['s']
for j,color,ls,name in [(1,gray,'-','Uniform mixture'),(0,green,'-','MH-AMIS')]:
    low,high=ess_data['ci'][:,:,j]
    ax.fill_between(ess_s,low,high,color=color,alpha=.16,lw=0)
    ax.plot(ess_s,low,color=color,lw=.65,ls=(0,(3,2)))
    ax.plot(ess_s,high,color=color,lw=.65,ls=(0,(3,2)))
    ax.plot(ess_s,ess_data['main'][:,j],color=color,lw=1.2,ls=ls,label=name)
ax.set(ylabel=r'$\mathrm{ESS}/N$',ylim=(0,1.02))
ax.set_yticks(np.arange(0,1.01,.2))
ax.legend(handles=[Line2D([],[],color=green,lw=1.2,label='MH-AMIS'),
                   Line2D([],[],color=gray,lw=1.2,label='Uniform mixture'),
                   Patch(facecolor=green,alpha=.16,label='95% bootstrap CI')],
          loc='upper right',frameon=False,handlelength=2.4,labelspacing=.35)

OUT.mkdir(parents=True,exist_ok=True)
pdf=OUT/'KCM_MLP6000_candidate_v4.pdf'
fig.savefig(pdf)
fig.savefig(pdf.with_suffix('.png'),dpi=220)
plt.close(fig)
destination=Path('figures')
if not args.preview:shutil.copy2(pdf,destination/'kcm_mlp6000_candidate_v4.pdf')
print(pdf)
