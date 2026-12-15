"""Add three response curves using the existing pool and exact finite-L references."""
from pathlib import Path as _PortablePath  # repository-relative execution
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, str((_PortablePath(__file__).resolve().parents[2] / "experiments") / 'flash_van_field2'))
from amis_plane_ess import Pool, estimate
from tm_field import observables_exact

def exact_point(pair):
    k,b = pair
    o = observables_exact(k,b,16,'OBC')
    return k,b,o['f'],o['m']

if __name__ == '__main__':
    base = (_PortablePath(__file__).resolve().parents[2] / "experiments") / 'flash_van_field2/out'
    # More points near B=0 resolve the steep low-temperature field response.
    positive = np.unique(np.round(np.r_[np.arange(0,.0601,.003),
                                       np.arange(.09,.3001,.03)],6))
    fields = np.r_[-positive[:0:-1],positive]
    temps = [.2,.5,.7]
    cache = np.load(base/'exact_L16_OBC_grid.npz')['rows']
    exact = {(round(k,6),round(b,6)):(f,m) for k,b,f,m,c in cache}
    todo = [(k,float(b)) for k in temps for b in positive
            if (round(k,6),round(float(b),6)) not in exact]
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(exact_point,pair) for pair in todo]
        for i,fu in enumerate(as_completed(futures)):
            k,b,f,m = fu.result()
            exact[(round(k,6),round(b,6))]=(f,m)
            if (i+1)%10 == 0 or i+1 == len(todo):
                print(f'exact references {i+1}/{len(todo)}',flush=True)
    pool = Pool(base/'field_L16_fisher/pool_L16_OBC.npz')
    rng = np.random.default_rng(20261011)
    rows=[]
    for k in temps:
        for b in fields:
            fex,mex = exact[(round(k,6),round(abs(float(b)),6))]
            # Only the reference uses exact spin-flip symmetry. Estimates at
            # positive and negative field are evaluated independently.
            mex = 0. if b == 0 else np.sign(b)*mex
            r=estimate(pool,k,float(b),40000,rng,n_boot=0)
            rows.append([k,b,r['f'],fex,r['m'],mex,r['ess_frac']])
        print(f'estimates completed beta {k}',flush=True)
    np.savetxt(base/'field_L16_fisher/response_extra_20261011.txt',rows,
               header='K B f f_exact m m_exact ess_frac',fmt='%.10e')
