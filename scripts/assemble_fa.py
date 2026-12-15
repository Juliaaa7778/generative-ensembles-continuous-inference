from pathlib import Path
import numpy as np
import json
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'experiments/flash_van/KCM_SCGF_demo/architecture_comparison_20261012/final_mlp6000'
import shutil
D.mkdir(parents=True,exist_ok=True)
reference=ROOT/'reproduction-runs/references/exact_grid81.npz'
if not reference.exists(): reference=ROOT/'data/fa/exact_grid81.npz'
shutil.copy2(reference,D/'exact_grid81.npz')
seeds=[2026101211,2026101212,2026101213]
ref=np.load(D/'exact_grid81.npz');s=ref['s'];exact=ref['theta'];scale=np.max(abs(exact))
main=[];draws=[]
for seed in seeds:
 b=np.load(D/f'seed_{seed}/joint_bootstrap.npz')
 np.testing.assert_array_equal(b['s'],s)
 assert b['replicates'].shape==(200,81,2,2)
 assert np.isfinite(b['replicates']).all()
 assert np.all((b['replicates'][...,1]>0)&(b['replicates'][...,1]<=1+1e-12))
 main.append(b['main']);draws.append(b['replicates'])
main=np.stack(main);draws=np.stack(draws)
m=main.mean(0);r=draws.mean(0)
err=abs(m[:,:,0]-exact[:,None])/scale
np.savez_compressed(D/'full_bootstrap.npz',s=s,exact=exact,main=m,replicates=r,scale=scale,
 theta_ci=np.quantile(r[...,0],[.025,.975],axis=0),
 error_ci=np.quantile(abs(r[...,0]-exact[None,:,None])/scale,[.025,.975],axis=0),
 ess_ci=np.quantile(r[...,1],[.025,.975],axis=0),independent_pool_main=main)
np.savez_compressed(D/'ess_mean_bootstrap.npz',s=s,main=m[...,1],replicates=r[...,1],ci=np.quantile(r[...,1],[.025,.975],axis=0))
np.savetxt(D/'main_results.txt',np.column_stack((s,exact,m[...,0],err,m[...,1])),header='s theta_exact theta_mh theta_uniform error_mh error_uniform ess_mh ess_uniform',fmt='%.16e')
summary=dict(checkpoint='MLP reverse 6000',forward_kl=False,training_seeds=1,pool_seeds=seeds,n_per_anchor=10000,n_anchors=21,trajectories_per_pool=210000,mh_steps=210000,target_points=81,bootstrap_per_pool=200,mean_ess=m[...,1].mean(0).tolist(),min_ess=m[...,1].min(0).tolist(),error_median=np.median(err,axis=0).tolist(),error_max=err.max(0).tolist(),individual_pool_min_ess=main[...,1].min(1).tolist(),individual_pool_mean_ess=main[...,1].mean(1).tolist(),individual_pool_max_error=(abs(main[...,0]-exact[None,:,None])/scale).max(1).tolist(),both_panels_share_all_data=True,ci_scope='fixed trained network, percentile bootstrap of mean over three independent trajectory pools',smoothing=False)
(D/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
