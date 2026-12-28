"""Final physical sizes. No tight-bbox export and no downstream resizing."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.text import Text
from matplotlib.legend import Legend
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'figures'

def apply_style():
 plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
  'mathtext.fontset':'stix','font.size':8,'axes.labelsize':9,'axes.titlesize':9,
  'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
  'axes.linewidth':.8,'lines.linewidth':1.2,'lines.markersize':3,
  'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
  'axes.spines.top':True,'axes.spines.right':True,'pdf.fonttype':42,'ps.fonttype':42,
  'savefig.bbox':None,'axes.labelpad':3,'xtick.major.pad':3,'ytick.major.pad':3,
  'figure.dpi':120,'savefig.dpi':240,'legend.frameon':False})

def layout(kind):
 apply_style()
 if kind=='A':
  size=(7,2.65);rects=[(.51,.42,2.5,2.),(4.10,.42,2.5,2.)]
 elif kind=='B':
  size=(7,2.25);rects=[(.43,.43,1.63,1.63),(2.55,.43,1.63,1.63),(4.67,.43,1.63,1.63)]
 elif kind=='C':
  size=(7,5.1);rects=[(.51,2.96,2.2,1.804),(3.94,2.96,2.2,1.804),(.51,.47,2.2,1.804),(3.94,.47,2.2,1.804)]
 elif kind=='D':
  size=(3.375,2.55);rects=[(.56,.42,2.5,2.)]
 fig=plt.figure(figsize=size)
 axes=[fig.add_axes([x/size[0],y/size[1],w/size[0],h/size[1]]) for x,y,w,h in rects]
 for ax,(_,_,w,h) in zip(axes,rects):ax.set_box_aspect(h/w)
 fig._main_axes=axes;fig._layout_kind=kind
 return fig,axes

def label(ax,letter):
 # Consistent outside position avoids legends/data in top-left corners.
 ax.text(0,1.025,f'({letter})',transform=ax.transAxes,fontsize=9.5,fontweight='bold',va='bottom',ha='left')

def inset(ax,rect):
 z=ax.inset_axes(rect);z._is_inset=True
 z.tick_params(which='both',labelsize=6.5,length=2,pad=1.5)
 return z

def colorbar(fig,ax,pc,**kwargs):
 p=ax.get_position();cax=fig.add_axes([p.x1+.10/fig.get_figwidth(),p.y0,.075/fig.get_figwidth(),p.height])
 cb=fig.colorbar(pc,cax=cax,**kwargs);cb.ax.tick_params(labelsize=8,direction='in',length=2,pad=2);cb.ax.minorticks_off();return cb

def finish(fig,name):
 for ax in fig.axes:
  for z in [ax]+list(ax.child_axes):
   for spine in z.spines.values():spine.set_visible(True);spine.set_linewidth(.8)
   for t in z.get_legend().get_texts() if z.get_legend() else []:t.set_fontsize(8)
   if z in ax.child_axes or getattr(z,'_is_inset',False):
    z.tick_params(which='both',direction='in',top=True,right=True,labelsize=6.5)
    z.xaxis.label.set_fontsize(7);z.yaxis.label.set_fontsize(7)
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 outside=[]
 hidden_tick_labels=set()
 for ax in fig.axes:
  for z in [ax]+list(ax.child_axes):
   for axis in [z.xaxis,z.yaxis]:
    lo,hi=sorted(axis.get_view_interval())
    for tick in axis.get_major_ticks()+axis.get_minor_ticks():
     if not lo-1e-12 <= tick.get_loc() <= hi+1e-12:
      hidden_tick_labels.update([tick.label1,tick.label2])
 for t in fig.findobj(Text):
  if not t.get_visible() or not t.get_text() or t in hidden_tick_labels:continue
  b=t.get_window_extent(renderer)
  if b.width and b.height and (b.x0 < -1 or b.y0 < -1 or b.x1>fig.bbox.width+1 or b.y1>fig.bbox.height+1):outside.append(t.get_text())
 boxes=[(a.get_position().bounds*np.array([fig.get_figwidth(),fig.get_figheight(),fig.get_figwidth(),fig.get_figheight()])).tolist() for a in fig._main_axes]
 audit={'canvas_inches':fig.get_size_inches().tolist(),'axes_inches':boxes,'layout':fig._layout_kind,'text_outside_canvas':outside}
 OUT.mkdir(exist_ok=True)
 (OUT/(name+'.geometry.json')).write_text(json.dumps(audit,indent=2))
 if outside:raise RuntimeError(f'{name}: text outside canvas: {outside}')
 fig.savefig(OUT/(name+'.pdf'),bbox_inches=None,dpi=600)
 fig.savefig(OUT/(name+'.png'),bbox_inches=None)
 plt.close(fig)
 return audit
