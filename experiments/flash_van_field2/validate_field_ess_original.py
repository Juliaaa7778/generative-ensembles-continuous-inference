"""Compare the accelerated ESS calculation with untouched original estimators."""
from pathlib import Path as _PortablePath  # repository-relative execution
import json
from pathlib import Path
import sys
import numpy as np
import field_ess_full_bootstrap as fast

home=(_PortablePath(__file__).resolve().parents[2] / "experiments")
sys.path.insert(0,str(home/'flash_van_field2'))
sys.path.insert(0,str(home/'flash_van/ising3d'))
from amis_plane import Pool, estimate
from amis_3d import amis_estimate

results=[]
for mode in ['2d','3d']:
    fast.MODE=mode
    pool_path=home/('flash_van_field2/out/field_L16_fisher/pool_L16_OBC.npz'
                    if mode=='2d' else 'flash_van/ising3d/out/field_pool_seed20261011.npz')
    fast.load_pool(pool_path)
    fast.load_library(home/'flash_van_field2/field_ess_kernels.so')
    fast.STEPS=40000 if mode=='2d' else 92000
    identity=np.arange(fast.K*fast.M,dtype=np.int64)
    original=Pool(pool_path) if mode=='2d' else dict(np.load(pool_path))
    points=[(.2,-.3),(.45,0),(.7,.3)] if mode=='2d' else [(.15,-.1),(.275,0),(.4,.1)]
    for target in points:
        for adaptive in [True,False]:
            seed=81422
            value=fast.one_target(identity,*target,np.random.default_rng(seed),adaptive)
            if mode=='2d':
                ref=estimate(original,*target,fast.STEPS,np.random.default_rng(seed),uniform=not adaptive)['ess_frac']
            else:
                ref=amis_estimate(original,*target,fast.STEPS,np.random.default_rng(seed),adaptive=adaptive)['ess']
            np.testing.assert_allclose(value,ref,rtol=2e-12,atol=2e-14)
            results.append(dict(mode=mode,target=target,adaptive=adaptive,
                                accelerated=value,original=ref,error=abs(value-ref)))
    del original
dest=home/'flash_van_field2/out/field_ess_original_validation_20261011.json'
dest.write_text(json.dumps({'passed':True,'checks':results},indent=2))
print(json.dumps({'passed':True,'checks':len(results),
                  'max_absolute_error':max(r['error'] for r in results)}))
