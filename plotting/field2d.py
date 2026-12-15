from style import apply_style, layout, label, inset, finish
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/field2d'
ORIGINAL = DATA
OUT = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

apply_style()

mh = np.genfromtxt(DATA / 'plane_mh_ess_plane.txt', names=True)
uni = np.genfromtxt(DATA / 'plane_uni_ess_plane.txt', names=True)
dense = np.genfromtxt(DATA / 'field_dense_mh.txt', names=True)
extra = np.genfromtxt(DATA / 'response_extra_20261011.txt', names=True)
anchors = np.loadtxt(ORIGINAL / 'anchors.txt')
betas, fields = np.unique(mh['K']), np.unique(mh['B'])
nb, nf = len(betas), len(fields)
assert len(mh) == nb * nf == len(uni)
expected = np.array([(k, b) for k in betas for b in fields])
for table in (mh, uni):
    np.testing.assert_allclose(np.column_stack((table['K'], table['B'])), expected)

def grid(key):
    return mh[key].reshape(nb, nf)

def ess_summary(table, tag):
    boot = np.load(DATA / 'ess_full_bootstrap_2d.npz')
    np.testing.assert_allclose(boot['betas'], betas)
    np.testing.assert_allclose(boot['fields'], fields)
    method = 0 if tag == 'mh' else 1
    # Each replicate shares one stratified pool across all targets and reruns MH.
    return boot['mean'][:,method], boot['low'][:,method], boot['high'][:,method]

green, gray = '#2CA02C', '#666666'
fig, axes = layout('C')
for letter, ax in zip('abcd', axes): label(ax,letter)

ax = axes[0]
pc = ax.pcolormesh(betas, fields, grid('f').T, shading='nearest', edgecolors='none', linewidth=0, rasterized=True, cmap='viridis')
cs = ax.contour(betas, fields, grid('f_exact').T,
                levels=np.arange(-3.75, -1.99, .25), colors='white',
                linewidths=.7, linestyles='solid')
# Choose label positions inside the measured domain, avoiding clipped text.
label_positions=[]
for i, (level, segments) in enumerate(zip(cs.levels, cs.allsegs)):
    points = np.concatenate([seg for seg in segments if len(seg)], axis=0)
    distance = np.min(np.column_stack([
        (points[:,0]-.2)/.5, (.7-points[:,0])/.5,
        (points[:,1]+.3)/.6, (.3-points[:,1])/.6]),axis=1)
    preferred = points[:,1] >= 0 if i % 2 == 0 else points[:,1] <= 0
    candidates = np.where(preferred, distance, -np.inf)
    pick = points[np.argmax(candidates)]
    label_positions.append(tuple(pick))
def contour_label(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.')
ax.clabel(cs,inline=True,fontsize=7,fmt=contour_label,manual=label_positions)
pos = ax.get_position()
cax = fig.add_axes([pos.x1 + .015, pos.y0, .013, pos.height])
cb = fig.colorbar(pc, cax=cax)
cb.set_label(r'$f(\beta,B)$', labelpad=5)
cb.ax.tick_params(labelsize=8, length=2, pad=2)

ax = axes[1]
errors = grid('rel_dev').T
assert np.all(errors > 0)
vmin = 10. ** np.floor(np.log10(errors.min()))
vmax = 10. ** np.ceil(np.log10(errors.max()))
pc = ax.pcolormesh(betas, fields, errors, shading='nearest', edgecolors='none', linewidth=0, rasterized=True, cmap='magma',
                   norm=LogNorm(vmin=vmin, vmax=vmax))
ax.plot(anchors[:, 0], anchors[:, 1], 'o', ms=2.6,
        mfc='none', mec='white', mew=.65, clip_on=False)
pos = ax.get_position()
cax = fig.add_axes([pos.x1 + .015, pos.y0, .013, pos.height])
cb = fig.colorbar(pc, cax=cax,
                  ticks=10. ** np.arange(np.log10(vmin), np.log10(vmax) + 1),
                  format=LogFormatterMathtext())
cb.set_label(r'Rel. Err. of $f$', labelpad=5)
cb.ax.minorticks_off()
cb.ax.tick_params(labelsize=8, length=2, pad=2)
for ax in axes[:2]:
    ax.set(xlabel=r'$\beta$', ylabel=r'$B$', xlim=(.15,.75), ylim=(-.35,.35))
    ax.set_xticks([.2,.3,.4,.5,.6,.7])
    ax.set_yticks(np.arange(-3,4)/10)

ax = axes[2]
temps = np.array([.2,.3,.44,.5,.6,.7])
colors = ['#0072B2','#56B4E9','#D55E00','#CC79A7','#009E73','#E69F00']
handles = []
for k, color in zip(temps, colors):
    source = dense if np.any(np.isclose(dense['K'],k)) else extra
    row = source[np.isclose(source['K'], k)]
    row = np.sort(row, order='B')
    ax.plot(row['B'], row['m_exact'], color=color, lw=1.1, ls='-')
    # Thin the plotted symbols only. All estimates remain in the saved table.
    pick = np.arange(0,len(row),10 if source is dense else 3)
    pick = np.unique(np.r_[pick,len(row)-1])
    ax.plot(row['B'][pick], row['m'][pick], ls='none', marker='o',
            ms=1.8, mfc=color, mec=color, mew=0)
    handles.append(Line2D([], [], color=color, ls='-', marker='o',
                         ms=1.8, mfc=color, mec=color, mew=0,
                         label=rf'$\beta={k:.2f}$'))
leg = ax.legend(handles=handles, loc='upper left', frameon=False,
                borderaxespad=.35, labelspacing=.35, handlelength=1.6,ncol=1,
                columnspacing=.7,handletextpad=.5,fontsize=8)
ax.add_artist(leg)
ax.legend(handles=[Line2D([], [], ls='none', marker='o', ms=1.8, mfc=gray,
                          mec=gray, mew=0, label='MH-AMIS'),
                   Line2D([], [], color=gray, lw=1.1, label='Exact reference')],
           loc='lower right', frameon=False, labelspacing=.35, handlelength=2.1,
           borderaxespad=.35)
ax.set(xlabel=r'$B$', ylabel=r'$m$', xlim=(-.3,.3), ylim=(-1.07,1.07))
ax.set_xticks([-.3,0,.3])
ax.set_yticks([-1,-.5,0,.5,1])

ax = axes[3]
summary = {}
for table, tag, color, style, label in [(mh, 'mh', green, '-', 'MH-AMIS'),
                                      (uni, 'uni', gray, '-', 'Uniform mixture')]:
    mean, lo, hi = ess_summary(table, tag)
    ax.fill_between(betas, lo, hi, color=color, alpha=.22, lw=0)
    for bound in (lo,hi):
        ax.plot(betas,bound,color=color,ls=(0,(3,2)),lw=.7,zorder=3)
    ax.plot(betas, mean, color=color, ls=style, lw=1.15, label=label)
    summary[tag] = {'mean': mean.tolist(), 'low': lo.tolist(), 'high': hi.tolist()}
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([],[],color='0.3',ls=(0,(3,2)),lw=.7))
labels.append('95% bootstrap CI')
ax.legend(handles, labels, loc='upper right', frameon=False, handlelength=2.2,
           labelspacing=.4, borderaxespad=.45)
ax.set(xlabel=r'$\beta$', ylabel=r'$\mathrm{ESS}/N$',
       xlim=(.2,.7), ylim=(0,1))
ax.set_xticks([.2,.3,.4,.5,.6,.7])
ax.set_yticks([0,.2,.4,.6,.8,1])

# Show the true interval near beta=.45 without enlarging its numerical width.
zoom=inset(ax,[.22,.275,.70,.19])
mean,lo,hi=ess_summary(mh,'mh')
zoom.fill_between(betas,lo,hi,color=green,alpha=.22,lw=0)
zoom.plot(betas,mean,color=green,lw=.9)
zoom.plot(betas,lo,color=green,ls=(0,(3,2)),lw=.65)
zoom.plot(betas,hi,color=green,ls=(0,(3,2)),lw=.65)
pick=(betas>=.423)&(betas<=.477)
bottom=lo[pick].min(); top=hi[pick].max(); pad=(top-bottom)*.18
zoom.set(xlim=(.423,.477),ylim=(bottom-pad,top+pad))
zoom.set_xticks([.425,.45,.475])
zoom.yaxis.set_major_locator(plt.MaxNLocator(2))
zoom.tick_params(labelsize=6,width=.5,length=2,pad=1.5)
zoom.set_xlabel(r'$\beta$',fontsize=7,labelpad=1)
zoom.set_ylabel(r'$\mathrm{ESS}/N$',fontsize=7,labelpad=1)
for spine in zoom.spines.values():
    spine.set_linewidth(.55)

finish(fig,'ising2d_field')
