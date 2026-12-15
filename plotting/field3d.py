from style import apply_style, layout, label, inset, finish
from pathlib import Path
import json
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/field3d'
OUT = ROOT/'figures'
source = DATA/'plane.json'
raw = json.loads(source.read_text())
betas, fields = np.array(raw['betas']), np.array(raw['fields'])
nb, nf = len(betas), len(fields)
assert raw['complete'] and len(raw['rows']) == nb*nf
expected = np.array([(b, f) for b in betas for f in fields])
np.testing.assert_allclose([(r['beta'], r['B']) for r in raw['rows']], expected)
def grid(key):
    return np.array([r[key] for r in raw['rows']]).reshape(nb, nf)

ref = np.genfromtxt(DATA/'ising3d_exact_magnetization.txt', names=True)
ess = np.load(DATA/'ess_full_bootstrap_3d.npz')
np.testing.assert_array_equal(ess['betas'], betas)
np.testing.assert_array_equal(ess['fields'], fields)
np.testing.assert_allclose(ess['mean'], ess['main_ess'].mean(axis=1))
ci = np.quantile(ess['ess_boot'].mean(axis=2), [.025, .975], axis=0)
np.testing.assert_array_equal(ci[0], ess['low'])
np.testing.assert_array_equal(ci[1], ess['high'])

apply_style()
green, gray = '#2CA02C', '#666666'
fig, axes = layout('C')
for letter, ax in zip('abcd', axes): label(ax,letter)

ax = axes[0]
pc = ax.pcolormesh(betas,fields,grid('f_mh').T,shading='nearest', edgecolors='none', linewidth=0, rasterized=True,cmap='viridis')
cs = ax.contour(betas,fields,grid('f_exact').T,levels=np.arange(-4.75,-2.99,.25),
                colors='white',linewidths=.7,linestyles='solid')
positions = []
for i, segments in enumerate(cs.allsegs):
    points = np.concatenate([seg for seg in segments if len(seg)],axis=0)
    margin = np.min(np.column_stack([(points[:,0]-.15)/.25,
                  (.4-points[:,0])/.25,(points[:,1]+.1)/.2,
                  (.1-points[:,1])/.2]),axis=1)
    preferred = points[:,1]>=0 if i%2==0 else points[:,1]<=0
    positions.append(tuple(points[np.argmax(np.where(preferred,margin,-np.inf))]))
ax.clabel(cs,inline=True,fontsize=7,manual=positions,
          fmt=lambda value:f'{value:.2f}'.rstrip('0').rstrip('.'))
pos = ax.get_position()
cax = fig.add_axes([pos.x1+.015,pos.y0,.013,pos.height])
cb = fig.colorbar(pc,cax=cax)
cb.set_label(r'$f(\beta,B)$',labelpad=5)
cb.ax.tick_params(labelsize=8,length=2,pad=2)

ax = axes[1]
error = grid('relerr_mh').T
vmin = 10.**np.floor(np.log10(error.min()))
vmax = 10.**np.ceil(np.log10(error.max()))
pc = ax.pcolormesh(betas,fields,error,shading='nearest', edgecolors='none', linewidth=0, rasterized=True,cmap='magma',
                  norm=LogNorm(vmin=vmin,vmax=vmax))
ax.plot(raw['anchors_K'],raw['anchors_B'],'o',ms=2.6,
        mfc='none',mec='white',mew=.65,clip_on=False)
pos = ax.get_position()
cax = fig.add_axes([pos.x1+.015,pos.y0,.013,pos.height])
cb = fig.colorbar(pc,cax=cax,ticks=10.**np.arange(np.log10(vmin),np.log10(vmax)+1),
                  format=LogFormatterMathtext())
cb.set_label(r'Rel. Err. of $f$',labelpad=5)
cb.ax.minorticks_off()
cb.ax.tick_params(labelsize=8,length=2,pad=2)
for ax in axes[:2]:
    ax.set(xlabel=r'$\beta$',ylabel=r'$B$',xlim=(.13,.42),ylim=(-.115,.115))
    ax.set_xticks([.15,.2,.25,.3,.35,.4])
    ax.set_yticks([-.1,-.05,0,.05,.1])

ax = axes[2]
temps = betas[[0,6,12,18,24]]
colors = ['#0072B2','#56B4E9','#D55E00','#009E73','#E69F00']
handles = []
for beta, color in zip(temps,colors):
    row = ref[np.isclose(ref['beta'],beta)]
    i = np.where(np.isclose(betas,beta))[0][0]
    ax.plot(row['B'],row['m_exact'],color=color,lw=1.1)
    ax.plot(fields,grid('m_mh')[i],ls='none',marker='o',ms=1.8,
            mfc=color,mec=color,mew=0)
    handles.append(Line2D([],[],color=color,lw=1.1,marker='o',ms=1.8,
                         mfc=color,mec=color,mew=0,label=rf'$\beta={beta:g}$'))
leg = ax.legend(handles=handles,loc='upper left',frameon=False,
                borderaxespad=.35,labelspacing=.35,handlelength=1.6,
                handletextpad=.5,fontsize=8)
ax.add_artist(leg)
ax.legend(handles=[Line2D([],[],ls='none',marker='o',ms=1.8,mfc=gray,mec=gray,
                          mew=0,label='MH-AMIS'),
                   Line2D([],[],color=gray,lw=1.1,label='Exact reference')],
          loc='lower right',frameon=False,labelspacing=.35,handlelength=2.1,
          borderaxespad=.35)
ax.set(xlabel=r'$B$',ylabel=r'$m$',xlim=(-.1,.1),ylim=(-1.07,1.07))
ax.set_xticks([-.1,-.05,0,.05,.1])
ax.set_yticks([-1,-.5,0,.5,1])

ax = axes[3]
for method,color,label in [(0,green,'MH-AMIS'),(1,gray,'Uniform mixture')]:
    ax.fill_between(betas,ess['low'][:,method],ess['high'][:,method],
                    color=color,alpha=.22,lw=0)
    for bound in ['low','high']:
        ax.plot(betas,ess[bound][:,method],color=color,ls=(0,(3,2)),lw=.7)
    ax.plot(betas,ess['mean'][:,method],color=color,lw=1.15,label=label)
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([],[],color='0.3',ls=(0,(3,2)),lw=.7))
labels.append('95% bootstrap CI')
ax.legend(handles,labels,loc='upper right',bbox_to_anchor=(1,1),frameon=False,
          labelspacing=.28,borderaxespad=.15,handlelength=2.2,fontsize=8)
ax.set(xlabel=r'$\beta$',ylabel=r'$\mathrm{ESS}/N$',xlim=(.15,.4),ylim=(0,1.1))
ax.set_xticks([.15,.2,.25,.3,.35,.4])
ax.set_yticks([0,.2,.4,.6,.8,1])
zoom = inset(ax,[.23,.40,.70,.18])
zoom.fill_between(betas,ess['low'][:,0],ess['high'][:,0],color=green,alpha=.22,lw=0)
zoom.plot(betas,ess['mean'][:,0],color=green,lw=.9)
for bound in ['low','high']:
    zoom.plot(betas,ess[bound][:,0],color=green,ls=(0,(3,2)),lw=.65)
pick = (betas>=.254)&(betas<=.296)
bottom = ess['low'][pick,0].min()
top = ess['high'][pick,0].max()
pad = (top-bottom)*.18
zoom.set(xlim=(.254,.296),ylim=(bottom-pad,top+pad))
zoom.set_xticks([.26,.275,.29])
zoom.yaxis.set_major_locator(plt.MaxNLocator(2))
zoom.tick_params(labelsize=6,width=.5,length=2,pad=1.5)
zoom.set_ylabel(r'$\mathrm{ESS}/N$',fontsize=7,labelpad=1)
for spine in zoom.spines.values():spine.set_linewidth(.55)

finish(fig,'ising3d_field')
