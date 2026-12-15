from style import apply_style, layout, label, inset as make_inset, finish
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

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/fa'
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

apply_style()
green,gray='#2CA02C','#666666'
fig,axes=layout('A')
for letter,ax in zip('ab',axes):
    label(ax,letter)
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
          loc='lower left',bbox_to_anchor=(.43,.10),frameon=False,
          handlelength=2.4,labelspacing=.35,borderaxespad=0)
inset=make_inset(ax,[.48,.46,.49,.40])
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
ess_data=np.load(DATA/'ess_mean_bootstrap.npz')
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

finish(fig,'fa_neural')
