"""Rebuild OBC exact references using Kac-Ward sparse determinants.

C/N uses a five-point derivative of exact logZ, not a noisy fitted free energy.
Compare h and 2h at every point. The MH-AMIS observable remains variance based.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,argparse,time
from pathlib import Path
import numpy as np
import networkx as nx
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/pykacward/src'))
from pykacward import LatticeIsing

def model(L):
 g=nx.grid_2d_graph(L,L);nx.set_edge_attributes(g,1.,'weight');return LatticeIsing(g)
def cv(m,b,h):
 z=[m.logZ(b+i*h) for i in (-2,-1,0,1,2)]
 return b*b*(-z[0]+16*z[1]-30*z[2]+16*z[3]-z[4])/(12*h*h*m.num_nodes),z[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--sizes',type=int,nargs='+',default=[16,32,64]);p.add_argument('--step',type=float,default=0.0001);args=p.parse_args()
 out=ROOT/'data/references';out.mkdir(parents=True,exist_ok=True)
 # Independent exact-enumeration validation on a small lattice.
 small=model(3); states=2*((np.arange(512)[:,None]>>np.arange(9))&1)-1
 edges=list(nx.grid_2d_graph(3,3).edges()); E=-sum(states[:,i[0]*3+i[1]]*states[:,j[0]*3+j[1]] for i,j in edges)
 validation=[]
 for b in [.1,.44,1.]:
  w=np.exp(-b*E);w/=w.sum();exact=b*b*(w@E**2-(w@E)**2)/9
  numeric,_=cv(small,b,args.step);analytic=small.specific_heat(b)/9
  assert abs(exact-numeric)<2e-6 and abs(exact-analytic)<1e-10
  validation.append(dict(beta=b,enumeration=exact,finite_difference=numeric,analytic=analytic))
 audit=dict(method='Kac-Ward log determinant; five-point second derivative',h=args.step,small_lattice=validation,sizes={})
 for L in args.sizes:
  m=model(L); folder={16:'L16_observables_2',32:'L32_observables',64:'L64_observables_2'}[L]
  b=np.loadtxt(ROOT/'data/zero_field'/folder/'specific_heat_data.txt',skiprows=2)[:,0]
  rows=[];start=time.time()
  for i,x in enumerate(b):
   c,z=cv(m,x,args.step);c2,_=cv(m,x,2*args.step)
   assert np.isfinite(c) and c>0 and abs(c-c2)<2e-5,(L,x,c,c2)
   rows.append([x,z,-z/(x*L*L),c,c2,abs(c-c2)])
   if i%30==0:print(f'L={L} {i+1}/{len(b)} beta={x:.4f} Cv/N={c:.8f}',flush=True)
  np.savetxt(out/f'kacward_L{L}.txt',rows,header='beta logZ f Cv_per_spin Cv_2h abs_step_difference',fmt='%.15g')
  audit['sizes'][str(L)]=dict(points=len(b),seconds=time.time()-start,max_step_difference=float(np.max(np.array(rows)[:,-1])))
  # Rebuild anchor free energies with the determinant itself (no differentiation).
  anchors=np.loadtxt(ROOT/'data/zero_field'/folder/next((ROOT/'data/zero_field'/folder).glob('*vfe_multitemp.txt')).name)[:,0]
  np.savetxt(out/f'anchors_L{L}.txt',[[x,m.logZ(x),-m.logZ(x)/(x*L*L)] for x in anchors],header='beta logZ f',fmt='%.16g')
  (out/'kacward_validation.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main()
