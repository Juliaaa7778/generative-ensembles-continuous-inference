"""Finite-time FA reference, independent of historical intermediate directories."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/flash_van/KCM_SCGF_demo'))
from kcm_model import KCM1D
from kcm_large import exact_scgf_finite_time
if __name__=='__main__':
 model=KCM1D(L=16,model='FA',c=.5);s=np.linspace(-1.,1.5,81)
 theta=[]
 for v in s:
  theta.append(exact_scgf_finite_time(model,float(v),20.))
  print(v,theta[-1],flush=True)
 out=ROOT/'reproduction-runs/references';out.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out/'exact_grid81.npz',s=s,theta=theta)
