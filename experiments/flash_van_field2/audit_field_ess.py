"""Independent ESS checks against the balanced cached pool. Run after staging the archived balanced pool."""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str((_PortablePath(__file__).resolve().parents[2] / "experiments") / 'flash_van_field2'))
from amis_plane_ess import Pool, estimate

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
a = ap.parse_args()
base = (_PortablePath(__file__).resolve().parents[2] / "experiments") / 'flash_van_field2/out'
pool = Pool(base / 'field_L16_fisher/pool_L16_OBC.npz')
cached = np.load(base / 'exact_L16_OBC_grid.npz')['rows']
exact = {(round(k, 6), round(b, 6)): (f, m, c) for k,b,f,m,c in cached}
assert np.unique(pool.anchors, axis=0).shape[0] == pool.n_anchor == 44
assert pool.N == 256 and pool.M == 40000

records = []
for k in [.2, .3, .45, .6, .7]:
    for b in [-.3, 0., .3]:
        fe = exact[(round(k, 6),round(b, 6))][0]
        lw = k*pool.s2 + b*pool.s1 - pool.lq_unif
        lz = logsumexp(lw) - np.log(pool.n_pool)
        # Calculate moments independently, using scaled raw weights.
        w = np.exp(lw - lw.max())
        ess = w.mean() ** 2 / np.mean(w*w)
        sub = []
        for offset in [0, pool.M//2]:
            selected = np.concatenate([np.arange(i*pool.M+offset,
                                      i*pool.M+offset+pool.M//2)
                                       for i in range(pool.n_anchor)])
            ws = w[selected]
            sub.append(float(ws.mean()**2/np.mean(ws*ws)))
        repeats = []
        for seed in range(8):
            r = estimate(pool,k,b,40000,np.random.default_rng(seed),uniform=True)
            repeats.append(r['ess_frac'])
        adaptive = []
        for seed in range(3):
            r = estimate(pool,k,b,40000,np.random.default_rng(seed),uniform=False)
            adaptive.append({'ess':r['ess_frac'], 'f_rel_error':abs((r['f']-fe)/fe)})
        rec = dict(beta=k,B=b,full_pool_ess=float(ess),half_pool_ess=sub,
                   full_pool_f_rel_error=float(abs((-lz/(k*pool.N)-fe)/fe)),
                   uniform_seed_ess=repeats, adaptive_seed_results=adaptive,
                   max_normalized_weight=float(w.max()/w.sum()))
        records.append(rec)
        print(json.dumps(rec),flush=True)

report = {'n_anchor':pool.n_anchor,'samples_per_anchor':pool.M,
          'total_pool_samples':pool.n_pool,'records':records,
          'uniform_used_samples':44*(40000//44), 'adaptive_used_samples':40000,
          'uniform_alpha':1/44,
          'note':'ESS fractions describe overlap, not a guarantee of estimator variance or independence. Repeated draws here use the fixed existing pool.'}
Path(a.out).write_text(json.dumps(report, indent=2))
