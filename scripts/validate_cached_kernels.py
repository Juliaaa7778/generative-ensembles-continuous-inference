"""Compare native kernels to Python with the archived paper caches, on CPU."""
from pathlib import Path
import os,subprocess,sys,json
ROOT=Path(__file__).resolve().parents[1]
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
results=[]
for mode,pool,grid in [('2d','flash_van_field2/out/field_L16_fisher/pool_L16_OBC.npz','field2d/plane_mh_ess_plane.txt'),('3d','flash_van/ising3d/out/field_pool_seed20261011.npz','field3d/plane.json')]:
 cmd=[sys.executable,str(ROOT/'experiments/flash_van_field2/field_ess_full_bootstrap.py'),'--mode',mode,'--pool',str(ROOT/'experiments'/pool),'--grid',str(ROOT/'data'/grid),'--library',str(ROOT/'experiments/flash_van_field2/field_ess_kernels.so'),'--out',str(ROOT/'reproduction-runs/validation'/mode),'--validate-only']
 x=subprocess.run(cmd,env=env,cwd=ROOT,check=True,text=True,stdout=subprocess.PIPE);print(x.stdout)
 results.append({'mode':mode,'result':json.loads(x.stdout.strip().splitlines()[-1])})
code="import sys;sys.path.insert(0,'experiments/flash_van_mpvan');import wpe_bootstrap_20261013 as w;d=w.load('experiments/flash_van_mpvan/runs/figure_single360k_20261013/warm/extended_pool.npz','warm');w.validate(d)"
x=subprocess.run([sys.executable,'-c',code],env=env,cwd=ROOT,check=True,text=True,stdout=subprocess.PIPE);print(x.stdout)
results.append({'mode':'wpe','result':x.stdout.strip()})
(ROOT/'provenance/kernel_validation.json').write_text(json.dumps(results,indent=2))
