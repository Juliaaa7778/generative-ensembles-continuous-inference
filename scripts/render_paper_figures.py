import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
 os.environ.setdefault(k,'1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
import sys,json,types,importlib.util,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.path import Path as MPath
from matplotlib.colors import LogNorm,to_hex
from matplotlib.ticker import FixedLocator,MaxNLocator,LogLocator,NullFormatter
from PIL import Image,ImageDraw
E=Path(__file__).resolve().parents[1];D=E/'data/paper_final';OUT=E/'figures';OUT.mkdir(exist_ok=True)
R=E;G='#1B7837';GRAY='#4D4D4D';O='#C85A32';BLUE='#2B6CB0'
spec=importlib.util.spec_from_file_location('style',E/'plotting/style.py');style=importlib.util.module_from_spec(spec);sys.modules['style']=style;spec.loader.exec_module(style)
oldlayout=style.layout
RC={'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':8.5,'axes.labelsize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8,'legend.frameon':False,'axes.linewidth':.9,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.size':4.,'ytick.major.size':4.,'xtick.major.width':.85,'ytick.major.width':.85,'xtick.minor.size':2.2,'ytick.minor.size':2.2,'xtick.minor.width':.6,'ytick.minor.width':.6,'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':120,'savefig.dpi':240,'savefig.bbox':None}
def apply():plt.rcParams.update(RC)
style.apply_style=apply
style.OUT=OUT
AUDIT=[]
def line_hits(ax,box):
 hits=[]
 for i,line in enumerate(ax.lines):
  if not line.get_visible():continue
  verts=line.get_transform().transform(line.get_xydata())
  if line.get_linestyle() not in ['None','none',''] and MPath(verts).intersects_bbox(box.padded(1),filled=False):hits.append(i)
  if line.get_marker() not in [None,'None','none',''] and any(box.padded(1).contains(*v) for v in verts):hits.append(i)
 for col in ax.collections:
  if isinstance(col,LineCollection):
   for seg in col.get_segments():
    if MPath(col.get_transform().transform(seg)).intersects_bbox(box,filled=False):hits.append('errorbar')
 return hits

def standard(fig,name):
 for ax in fig.axes:
  for z in [ax]+list(ax.child_axes):
   inset=z in ax.child_axes
   for s in z.spines.values():s.set_linewidth(.9);s.set_visible(True)
   z.tick_params(which='major',direction='in',top=True,right=True,length=4,width=.85,labelsize=8.5 if not inset else 6.5)
   z.tick_params(which='minor',direction='in',top=True,right=True,length=2.2,width=.6)
   z.xaxis.label.set_fontsize(9.5 if not inset else 7);z.yaxis.label.set_fontsize(9.5 if not inset else 7)
   z.set_title('')
   for t in z.texts:
    if t.get_text() in ['(a)','(b)','(c)','(d)']:t.set_fontsize(10);t.set_weight('bold')
   for l in z.lines:
    if l.get_label() in ['MIS','MH-AMIS','Uni-AMIS']:l.set_label('Uni-MIS')
   for leg in z.findobj(Legend):
    leg.set_frame_on(False)
    for t in leg.get_texts():
     t.set_fontsize(8)
     if t.get_text() in ['MIS','MH-AMIS','Uni-AMIS']:t.set_text('Uni-MIS')
   if 'ESS' in z.get_ylabel() and name!='fig3_efficiency':
    assert z.get_ylim()[1]<=1.00000001
    z.yaxis.set_major_locator(FixedLocator([v for v in z.get_yticks() if z.get_ylim()[0]<=v<=min(z.get_ylim()[1],1.)]))
   for col in z.collections:
    if name!='fig3_efficiency':col.set_rasterized(False)
 if name=='fig2_observables':
  for leg in fig.findobj(Legend):
   for h,t in zip(leg.legend_handles,leg.get_texts()):
    if t.get_text() in ['Exact','Uni-MIS','VAN']:h.set_color(GRAY)
  for l in fig._main_axes[1].lines:
   if l.get_linestyle()=='--':l.set_alpha(1)
 # twin axes: do not draw the inactive scale's right/left ticks on top of each other.
 if name=='fig2_observables':fig._main_axes[0].tick_params(right=False);fig.axes[2].tick_params(left=False)

def quality(fig,name):
 fig.set_dpi(240);fig.canvas.draw();renderer=fig.canvas.get_renderer();hidden=set()
 # Move colliding corner tick text inward while keeping tick coordinates unchanged.
 for ax in fig.axes:
  for z in [ax]+list(ax.child_axes):
   yl,yh=sorted(z.get_ylim());xl,xh=sorted(z.get_xlim())
   yt=[t.label1 for t in z.yaxis.get_major_ticks() if yl<=t.get_loc()<=yh and t.label1.get_visible()]
   for t in z.xaxis.get_major_ticks():
    if xl<=t.get_loc()<=xh and any(t.label1.get_window_extent(renderer).overlaps(y.get_window_extent(renderer)) for y in yt):t.label1.set_ha('left')
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 for ax in fig.axes:
  for z in [ax]+list(ax.child_axes):
   for axis in [z.xaxis,z.yaxis]:
    lo,hi=sorted(axis.get_view_interval())
    for tick in axis.get_major_ticks()+axis.get_minor_ticks():
     if not lo-1e-12<=tick.get_loc()<=hi+1e-12:hidden.update([tick.label1,tick.label2])
 visible=[];outside=[]
 for t in fig.findobj(Text):
  if t in hidden or not t.get_visible() or not t.get_text():continue
  b=t.get_window_extent(renderer)
  if b.width<=0 or b.height<=0:continue
  visible.append((t.get_text(),b))
  if b.x0<-.5 or b.y0<-.5 or b.x1>fig.bbox.width+.5 or b.y1>fig.bbox.height+.5:outside.append(t.get_text())
 overlaps=[]
 for i,(a,ab) in enumerate(visible):
  for b,bb in visible[i+1:]:
   if ab.overlaps(bb):overlaps.append([a,b])
 legend_hits=[];annotation_hits=[]
 for ax in fig.axes:
  for z in [ax]+list(ax.child_axes):
   for leg in [c for c in z.get_children() if isinstance(c,Legend)]:
    b=leg.get_window_extent(renderer);h=line_hits(z,b)
    if h:legend_hits.append({'labels':[t.get_text() for t in leg.get_texts()],'hits':h})
    if any(b.overlaps(ins.get_window_extent()) for ins in z.child_axes):legend_hits.append({'inset_overlap':True})
   for t in z.texts:
    if t.get_text().startswith('('):continue
    if name in ['ising2d_field','ising3d_field'] and z in fig._main_axes[:2]:continue # intentional contour labels
    b=t.get_window_extent(renderer)
    hits=line_hits(z,b)
    if any(b.overlaps(p.get_window_extent(renderer)) for p in z.patches):hits.append('bar')
    if hits:annotation_hits.append([t.get_text(),hits])
 rec=dict(figure=name,canvas_inches=fig.get_size_inches().tolist(),outside_text=outside,text_overlaps=overlaps,legend_hits=legend_hits,annotation_hits=annotation_hits,
  legends=[[t.get_text() for t in leg.get_texts()] for leg in fig.findobj(Legend)],
  lines=[dict(label=l.get_label(),color=to_hex(l.get_color()),style=l.get_linestyle()) for ax in fig.axes for z in [ax]+list(ax.child_axes) for l in z.lines],
  ess_axes=[{'ylim':z.get_ylim(),'ticks':z.get_yticks().tolist()} for ax in fig.axes for z in [ax]+list(ax.child_axes) if 'ESS' in z.get_ylabel()])
 rec['all_automatic_geometry_checks_pass']=not any([outside,overlaps,legend_hits,annotation_hits])
 AUDIT.append(rec);print(name,{k:rec[k] for k in ['outside_text','text_overlaps','legend_hits','annotation_hits']},flush=True)
 fig.savefig(OUT/(name+'.pdf'),dpi=240);fig.savefig(OUT/(name+'.png'),dpi=240)
 plt.close(fig)

def finish(fig,name):
 original_xy={id(l):l.get_xydata().copy() for ax in fig.axes for z in [ax]+list(ax.child_axes) for l in z.lines}
 axes=fig._main_axes
 if name=='fig1_free_energy':
  for ax in axes:
   for line in ax.lines:
    if line.get_label()=='Exact':line.set_color(GRAY);line.set_linestyle('-');line.set_linewidth(1.5);line.set_alpha(1)
    elif line.get_label()=='MIS':line.set_color(G);line.set_linestyle('--');line.set_alpha(1)
    elif line.get_label()=='VaTD':line.set_color(O);line.set_linestyle('-.')
   for col in ax.collections:col.set_facecolor(G);col.set_alpha(.22)
  for i,ax in enumerate(axes):
   for j,line in enumerate(ax.child_axes[0].lines):line.set_color(O if i==0 and j==0 else G)
   for col in ax.child_axes[0].collections:col.set_facecolor(G);col.set_alpha(.22)
  axes[0].child_axes[0].lines[0].set_linestyle('-.')
  axes[0].legend(loc='lower right',frameon=False)
  handles,labels=axes[1].get_legend_handles_labels();handles.append(Patch(color=G,alpha=.22));labels.append('95% bootstrap CI')
  axes[1].legend(handles,labels,loc='lower right',frameon=False,labelspacing=.25,handlelength=1.6)
 if name in ['fa_neural','ising2d_field','ising3d_field']:
  ax=axes[1] if name=='fa_neural' else axes[3]
  for col in list(ax.collections):col.remove()
  for line in list(ax.lines):
   if line.get_label() not in ['TA-MIS','MIS']:line.remove()
  ax.set_ylim(0,1);ax.set_yticks([0,.2,.4,.6,.8,1])
  ax.legend(loc='upper right',handlelength=1.6,labelspacing=.2)
 if name=='wpe_single':axes[0].set_ylim(-2.9,.45)
 if name=='ising2d_field':
  leg=axes[2].get_legend();handles=leg.legend_handles;labels=[t.get_text() for t in leg.get_texts()];leg.remove()
  axes[2].legend(handles,labels,loc='lower right',handlelength=1.25,handletextpad=.4,borderaxespad=.3,labelspacing=.25)
 if name in ['ising3d_field','fig2_observables']:
  pos=axes[0].get_position();axes[0].set_position([pos.x0+.011,pos.y0,pos.width,pos.height])
  if name=='fig2_observables':fig.axes[2].set_position(axes[0].get_position())
 for ax in axes:
  for line in ax.lines:
   if to_hex(line.get_color()).lower()==GRAY.lower() and name in ['fa_neural','xy_continuous','wpe_single']:
    line.set_linewidth(1.5);line.set_linestyle('-')
  for leg in ax.findobj(Legend):
   for handle,text in zip(leg.legend_handles,leg.get_texts()):
    if 'reference' in text.get_text() or text.get_text()=='Exact':
     if isinstance(handle,Line2D) and name!='fig2_observables':handle.set_linewidth(1.5)

 # Revision: green/charcoal physical-variable and temperature-series palette.
 if name=='fig2_observables':
  left=axes[0];right=fig.axes[2]
  for ax,col in [(left,G),(right,GRAY)]:
   for line in ax.lines:
    line.set_color(col)
    if line.get_marker() not in ['None','none','',None]:line.set_markeredgecolor(col)
   ax.yaxis.label.set_color(col);ax.tick_params(axis='y',labelcolor=col)
  left.spines['left'].set_color(G);right.spines['right'].set_color(GRAY)
  # Energy and magnetization also differ by line style.
  for line in right.lines:
   if line.get_linestyle() not in ['None','none','']:line.set_linestyle('-.')
  palette=[G,GRAY,O];marks=['o','s','^']
  for j,col in enumerate(palette):
   axes[1].lines[2*j].set_color(col);axes[1].lines[2*j].set_alpha(1)
   axes[1].collections[j].set_facecolor(col)
   from matplotlib.markers import MarkerStyle
   marker=MarkerStyle(marks[j]);axes[1].collections[j].set_paths([marker.get_path().transformed(marker.get_transform())])
  leg=axes[1].get_legend()
  for j in range(3):
   leg.legend_handles[j].set_color(palette[j]);leg.legend_handles[j].set_marker(marks[j]);leg.legend_handles[j].set_markersize(2.5)
 if name in ['ising2d_field','ising3d_field']:
  ax=axes[2];palette=[G,GRAY,O,'#73A982','#929292','#DDA47B'];marks=['o','s','^','D','v','P']
  for j in range(len(ax.lines)//2):
   line,points=ax.lines[2*j:2*j+2];col=palette[j]
   line.set_color(col);points.set_color(col);points.set_markerfacecolor(col);points.set_markeredgecolor(col);points.set_marker(marks[j]);points.set_markersize(2.3)
  for leg in ax.findobj(Legend):
   labels=[t.get_text() for t in leg.get_texts()]
   if labels and 'beta' in labels[0]:
    for j,h in enumerate(leg.legend_handles):
     h.set_color(palette[j]);h.set_markerfacecolor(palette[j]);h.set_markeredgecolor(palette[j]);h.set_marker(marks[j]);h.set_markersize(2.3)

 # Keep the prior percentile bands as-is; only colors/fonts change.
 standard(fig,name)
 # Sparse main x tick labels preserve the physical layouts with 8.5-pt typography.
 for ax in axes:
  if name in ['fig1_free_energy','fig2_observables']:ax.set_xticks([.2,.4,.6,.8,1.])
 for ax in fig.axes:
  for z in [ax]+list(ax.child_axes):
   for l in z.lines:
    if id(l) in original_xy:np.testing.assert_array_equal(l.get_xydata(),original_xy[id(l)])
 quality(fig,name)
 AUDIT[-1]['retained_line_coordinates_unchanged']=True
style.finish=finish
capture=types.ModuleType('plot_checks');capture.capture_finish=lambda fig,fn,name:fn(fig,name);sys.modules['plot_checks']=capture

for filename in ['plotting/fig1.py','plotting/fig2.py','plotting/field2d.py','special/plotting/fa.py','special/plotting/xy.py','special/plotting/field3d.py','special/plotting/wpe.py']:
 path=E/filename;source=path.read_text();style.DATA=E/'data'
 for old,new in [('#2CA02C',G),('#2ca02c',G),('#666666',GRAY),('#1f77b4',BLUE),('#d62728',O),('#e41a1c',O),('#377eb8',BLUE)]:source=source.replace(old,new)
 source=source.replace('alpha=.18','alpha=.22').replace('alpha=0.18','alpha=.22').replace('alpha=0.16','alpha=.22')
 if filename=='plotting/fig2.py':source=source.replace("color=cfg[\"color\"], ls='--'",f"color='{GRAY}', ls='--'")
 if filename=='plotting/field2d.py':source=source.replace('ax.clabel(cs,inline=True',"points=np.concatenate([seg for seg in cs.allsegs[0] if len(seg)],axis=0)\nlabel_positions[0]=tuple(points[np.argmin(abs(points[:,1]-.12))])\nax.clabel(cs,inline=True")
 # Keep every source recipe's figure output in the repository figures directory.
 source=source.replace("OUT = ROOT / 'figures'","OUT = Path('"+str(OUT)+"')")
 source=source.replace("MH-AMIS","Uni-MIS").replace("Uni-AMIS","Uni-MIS")
 exec(compile(source,str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
# Fig6: exact deterministic archived four-run aggregate; freeze the resulting arrays locally.
path=R/'plotting/anchors.py';source=path.read_text();style.DATA=R/'data'
source=source.replace('mean_err, lo_err, hi_err = bootstrap_ci(all_rel_errors)',"cached = Path('"+str(D/'fig6_existing_aggregate.npz')+"')\nif cached.exists():\n    archive=np.load(cached);mean_err,lo_err,hi_err=archive['mean'],archive['low_error'],archive['high_error']\nelse:\n    mean_err,lo_err,hi_err=bootstrap_ci(all_rel_errors)\n    np.savez(cached,mean=mean_err,low_error=lo_err,high_error=hi_err)")
source='from pathlib import Path\n'+source
source=source.replace('#2e7d32',G).replace('#66bb6a',G).replace('alpha=0.25','alpha=.22')
exec(compile(source,str(path),'exec'),{'__name__':'__main__','__file__':str(path)})

# New Fig3, exclusively from prepared bootstrap quantiles / immutable full table.
apply();fig=plt.figure(figsize=(7,2.25));axes=[fig.add_axes([x/7,.49/2.25,w/7,1.5/2.25]) for x,w in [(.49,1.90),(2.98,1.68),(5.10,1.23)]];fig._main_axes=axes
a,b,c=axes
z=np.load(D/'fig3_bootstrap_curves.npz');beta=z['beta'];styles=[(0,G,'TA-MIS (69k fresh)','-'),(2,GRAY,'Uni-MIS (690k full pool)','--'),(1,O,'Uni-MIS (69k matched)','-')]
for j,col,lab,ls in styles:
 a.fill_between(beta,z[f'{j}_low'],z[f'{j}_high'],color=col,alpha=.18,lw=0)
 a.plot(beta,z[f'{j}_median'],color=col,lw=1.15,ls=ls,label=lab)
a.set_yscale('log');a.set(xlabel=r'$\beta^*$',ylabel='Rel. Error',xlim=(.1,1));a.set_xticks([.2,.4,.6,.8,1])
ymin=min(z[f'{j}_low'].min() for j,_,_,_ in styles);ymax=max(z[f'{j}_high'].max() for j,_,_,_ in styles)
a.set_ylim(ymin*.12,ymax*1.2)
a.legend(loc='lower left',handlelength=1.1,handletextpad=.3,borderaxespad=.25,labelspacing=.12,fontsize=8)
s=json.loads((D/'fig3_summary.json').read_text());means=np.array([r['mean'] for r in s['stats']]);sd=np.array([r['std'] for r in s['stats']])
b.bar(np.arange(3),means/1e4,yerr=sd/1e4,color=[O,GRAY,G],width=.62,error_kw=dict(lw=.75,capsize=2,capthick=.75),zorder=2)
b.set_ylim(0,8.5);b.set_xlim(-.6,2.6);b.set_yticks([0,2,4,6,8]);b.set_ylabel(r'ESS ($\times 10^4$)');b.set_xticks([0,1,2],['matched\nUni-MIS\n69k','full pool\nUni-MIS\n690k','fresh\nTA-MIS\n69k']);b.tick_params(axis='x',labelsize=7)
for i in range(3):b.text(i,(means[i]+sd[i])/1e4+.18,f'{means[i]/1000:.1f}k',ha='center',va='bottom',fontsize=8)
w=np.load(D/'fresh_allocation.npz');alpha=w['alpha'];anchors=np.load(D/'ising64_alpha.npz')['anchors'].ravel()
def edges(x):return np.r_[x[0]-(x[1]-x[0])/2,(x[:-1]+x[1:])/2,x[-1]+(x[-1]-x[-2])/2]
pc=c.pcolormesh(edges(beta),edges(anchors),np.maximum(alpha.T,1e-6),cmap='inferno',norm=LogNorm(1e-6,1),rasterized=True)
c.set(xlabel=r'$\beta^*$',ylabel=r'$\beta_k$',xlim=(.1,1),ylim=(.1,1));c.set_xticks([.2,.4,.6,.8,1]);c.set_yticks([.2,.4,.6,.8,1])
cb=style.colorbar(fig,c,pc,ticks=[1e-6,1e-4,1e-2,1]);cb.set_label(r'$\alpha_k(\beta^*)$',labelpad=2)
for letter,ax in zip('abc',axes):style.label(ax,letter)
standard(fig,'fig3_efficiency');quality(fig,'fig3_efficiency')
stems=['fig1_free_energy','fig2_observables','fig3_efficiency','ising2d_field','fa_neural','fig_van_anchors','xy_continuous','ising3d_field','wpe_single']
contact=Image.new('RGB',(1800,2150),'white');draw=ImageDraw.Draw(contact)
for i,stem in enumerate(stems):
 im=Image.open(OUT/(stem+'.png')).convert('RGB');im.thumbnail((870,380),Image.Resampling.LANCZOS);x=15+(i%2)*900;y=10+(i//2)*430
 draw.text((x+10,y),f'Fig. {i+1}',fill='black');contact.paste(im,(x+(870-im.width)//2,y+25+(380-im.height)//2))
contact.save(OUT/'figure_overview.png',dpi=(240,240))
(D/'visual_audit.json').write_text(json.dumps(AUDIT,indent=2));(D/'style_config.json').write_text(json.dumps(RC,indent=2))
