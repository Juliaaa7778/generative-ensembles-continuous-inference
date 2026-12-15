"""Recover the original XY bootstrap draws without modifying original code.

Preserve the original random stream and all numerical results. Save the free
energy replicates previously reduced to summary columns, then calculate the
relative-deviation percentile interval with the TI reference held fixed.
"""
from pathlib import Path as _PortablePath  # repository-relative execution
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

BASE = Path(str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van_xy'))
sys.path.insert(0, str(BASE))
import amis_xy

OUT = BASE/'out/relative_error_bootstrap_20261011'
OUT.mkdir(exist_ok=True)
POOL = BASE/'out/xy_L16_main/xy_sample_pool.npz'
ORIGINAL = BASE/'out/xy_L16_main/amis_continuous.txt'
REF = BASE/'out/xy_L16_main/amis_vs_ti.txt'
old = np.loadtxt(ORIGINAL)
reference = np.loadtxt(REF)
source_hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (BASE/'amis_xy.py', POOL, ORIGINAL, REF)}
pool = amis_xy.XYSamplePoolBuilder.load(str(POOL))
percentile = np.percentile
captured = []
alphas = []
original_mh = amis_xy.mh_alpha

def record_percentile(values, quantiles, *args, **kwargs):
    assert np.shape(values) == (500,)
    assert np.array_equal(quantiles, [2.5,97.5])
    captured.append(np.array(values, copy=True))
    return percentile(values, quantiles, *args, **kwargs)

def record_alpha(*args, **kwargs):
    alpha, counts = original_mh(*args, **kwargs)
    alphas.append(alpha.copy())
    return alpha, counts

np.percentile = record_percentile
amis_xy.mh_alpha = record_alpha
keys = ['beta','f','logZ_per_site','rel_std','f_std','ess_frac',
        'E_per_site','Cv_per_site','m2','f_boot_lo','f_boot_hi','f_boot_std']
rng = np.random.default_rng(20260725)
targets = np.linspace(.4,2.,100)
rows = []
for i, beta in enumerate(targets):
    r = amis_xy.amis_estimate(pool,float(beta),200000,16,rng=rng,n_boot=500)
    row = np.array([r[k] for k in keys])
    rounded = np.array([float(f'{v:.10e}') for v in row])
    if not np.array_equal(rounded,old[i]):
        raise RuntimeError(f'Original numerical results not reproduced at row {i}, max difference {np.max(np.abs(rounded-old[i]))}')
    rows.append(row)
    np.savez_compressed(OUT/'replicates_partial.npz', beta=targets[:i+1],
                        f_boot=np.array(captured),alpha=np.array(alphas))
    print(f'{i+1}/100 original point and all bootstrap columns reproduced',flush=True)
np.percentile = percentile
fb = np.array(captured)
rel = np.abs((fb-reference[:,2,None])/reference[:,2,None])
lo, med, hi = np.percentile(rel,[2.5,50,97.5],axis=1)
np.savez_compressed(OUT/'xy_bootstrap_replicates.npz',beta=targets,
                    f_boot=fb,rel_boot=rel,alpha=np.array(alphas),f_reference=reference[:,2])
np.savetxt(OUT/'xy_relative_error_ci.txt',
           np.column_stack([targets,reference[:,3],lo,med,hi]),
           header='beta original_rel_error rel_lo95 rel_median rel_hi95',fmt='%.16e')
for p,h in source_hashes.items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
protocol = {'replicates':500,'seed':20260725,'MH_steps':200000,
            'anchors':20,'samples_per_anchor':10000,'L':16,
            'reference':'fixed TI values from original amis_vs_ti.txt',
            'bootstrap':'within-anchor stratified cached-pool resampling with original MH alpha fixed',
            'estimator':'design expectation of sample-reallocation estimator',
            'original_12_columns_exactly_reproduced_after_saved_precision':True,
            'source_hashes':source_hashes,'source_files_unchanged':True,
            'replicate_shape':list(fb.shape),
            'new_relative_error_interval_min':float(lo.min()),
            'new_relative_error_interval_max':float(hi.max()),
            'free_energy_CI_crosses_reference_count':int(np.sum((old[:,9]<=reference[:,2])&(old[:,10]>=reference[:,2])))}
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
print(json.dumps(protocol,indent=2),flush=True)
