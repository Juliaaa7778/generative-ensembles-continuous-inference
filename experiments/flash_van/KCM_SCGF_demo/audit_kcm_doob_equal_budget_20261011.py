"""Internal equal-budget comparison with the original fixed backward-vector proposal.

The original proposal is time homogeneous. Its h is obtained exactly at time t,
but it is not the exact time-dependent finite-horizon Doob sampler.
"""
from pathlib import Path as _PortablePath  # repository-relative execution
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import logsumexp
from scipy.sparse.linalg import expm_multiply
import scipy.sparse as sparse
import torch

root=(_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van/KCM_SCGF_demo'
sys.path.insert(0,str(root))
import evaluate_kcm_neural_20261011 as evaluator
from kcm_model import KCM1D
from neural_proposal import KCMRules
out=root/'results_neural_refined_20261011/doob_equal_budget'
out.mkdir(parents=True,exist_ok=True)
anchors=np.loadtxt(root/'results_neural_L16/anchors_FA_L16_c0.5_t20.0.txt')
N=1<<15
states=np.column_stack((np.ones(N),(np.arange(N)[:,None]>>np.arange(15))&1)).astype(float)
bare=KCMRules(16,'FA',.5,'cpu').rates(torch.from_numpy(states)).numpy()
neighbors=np.arange(N)[:,None]^np.r_[0,1<<np.arange(15)][None,:]
field=out/'exact_backward_fields.npz'
if field.exists():lh=np.load(field)['logh']
else:
    rows=np.repeat(np.arange(N),16);cols=neighbors.reshape(-1)
    off=sparse.csr_matrix((bare.reshape(-1),(rows,cols)),shape=(N,N))
    diagonal=sparse.diags(-bare.sum(-1))
    lh=np.column_stack([np.log(expm_multiply(20*(np.exp(-s)*off+diagonal),np.ones(N)))
                        for s in anchors])
    np.savez_compressed(field,logh=lh,anchors=anchors)
    print('Exact backward fields completed',flush=True)
rates=bare[:,:,None]*np.exp(lh[neighbors]-lh[:,None,:]-anchors[None,None,:])
escape=rates.sum(1)
evaluator.load_kernel((_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van_field2/field_ess_kernels.so')
summaries=[]
for seed in [20261021,20261022,20261023]:
    pool=evaluator.make_pool(anchors,lh,bare,rates,escape,2400,20.,seed)
    evaluator.K=np.ascontiguousarray(pool['K'],dtype=np.float64)
    evaluator.LP0=np.ascontiguousarray(pool['lp0'],dtype=np.float64)
    evaluator.G=np.ascontiguousarray(pool['G'],dtype=np.float64)
    evaluator.J=13;evaluator.PER=2400;evaluator.M=31200
    evaluator.LQU=logsumexp(evaluator.G-np.log(13),axis=1)
    evaluator.SG=np.linspace(-1,1.5,41);evaluator.SEED=seed
    _,main=evaluator.replicate(-1)
    np.savez_compressed(out/f'results_seed_{seed}.npz',s=evaluator.SG,main=main)
    summary={'seed':seed,'n_per':2400,'mean_ess':main[:,:,1].mean(0).tolist(),
             'min_ess':main[:,:,1].min(0).tolist()}
    summaries.append(summary);print(json.dumps(summary),flush=True)
(out/'summary.json').write_text(json.dumps({'seeds':summaries,
    'sampler':'original time-homogeneous finite-time backward-vector proposal',
    'internal_diagnostic_only':True,'equal_budget':31200},indent=2))
print('DOOB_DIAGNOSTIC_COMPLETE',flush=True)
