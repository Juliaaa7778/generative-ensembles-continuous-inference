"""Reproduce the original Figure 3 allocation map without running legacy plots."""
from pathlib import Path
import sys,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/flash_van'))
from plot_fig3_2 import compute_mcmc_alpha
p=argparse.ArgumentParser();p.add_argument('--pool',required=True);p.add_argument('--out',required=True);a=p.parse_args()
pool=dict(np.load(a.pool,allow_pickle=True));np.random.seed(7)
beta=np.linspace(pool['betas'].min(),pool['betas'].max(),100)
a_map=np.stack([compute_mcmc_alpha(pool,b,len(pool['energies']))[0] for b in beta],axis=1)
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
np.savetxt(out,a_map,header='K training anchors, T targets\nn_mcmc_steps = '+str(len(pool['energies']))+'\nrow = anchor k, column = target t\ntraining_betas: '+' '.join(map(str,pool['betas']))+'\ntarget_betas: '+' '.join(map(str,beta)))
