import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import AutoMinorLocator,MaxNLocator
from style import DATA,layout,label,colorbar,finish
D=DATA/'zero_field/L64_observables_2'
fig,axes=layout('B')
for i,(tag,title) in enumerate([('normalized','MH-AMIS'),('uniform','Uni-AMIS')]):
 ax=axes[i];d=np.loadtxt(D/f'{tag}_ess_results.txt',skiprows=2);t=np.loadtxt(D/f'{tag}_ess_results_training.txt',skiprows=2)
 ax.plot(d[:,0],d[:,2],color='#1f77b4',label=title)
 ax.plot(t[:,0],t[:,2],ls='none',marker='o',ms=1.15,color='#d62728',label='VAN')
 ax.set(xlabel=r'$\beta$',ylabel=r'$\mathrm{ESS}/N$',xlim=(.09,1.01))
 if i==0:ax.set_ylim(.47,.96)
 else:ax.set_ylim(.016,.062)
 ax.set_xticks([.25,.5,.75,1.]);ax.yaxis.set_major_locator(MaxNLocator(5));ax.legend(loc='upper left',labelspacing=.1,handlelength=1.1,borderaxespad=.25)
a=np.loadtxt(D/'alpha_matrix.txt')
lines=(D/'alpha_matrix.txt').read_text().splitlines();anchors=np.fromstring(lines[3].split(':')[1],sep=' ');targets=np.fromstring(lines[4].split(':')[1],sep=' ')
def edges(c):return np.r_[c[0]-(c[1]-c[0])/2,(c[1:]+c[:-1])/2,c[-1]+(c[-1]-c[-2])/2]
ax=axes[2];low=1e-5;high=min(1.,a.max()*1.05)
pc=ax.pcolormesh(edges(targets),edges(anchors),np.clip(a,low,None),cmap='magma',norm=LogNorm(low,high),shading='flat',edgecolors='none',linewidth=0,rasterized=True)
ax.set(xlim=(.1,1.),ylim=(.1,1.),xlabel=r'$\beta^\star$',ylabel=r'$\beta_k$');ax.set_xticks([.2,.4,.6,.8,1.]);ax.set_yticks([.2,.4,.6,.8,1.]);ax.tick_params(top=False,right=False)
cb=colorbar(fig,ax,pc);cb.set_label(r'$\alpha_k(\beta^\star)$',labelpad=2)
for letter,ax in zip('abc',axes):label(ax,letter)
finish(fig,'fig3_efficiency')
