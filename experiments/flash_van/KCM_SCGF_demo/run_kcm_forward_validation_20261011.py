from pathlib import Path as _PortablePath  # repository-relative execution
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=(_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van/KCM_SCGF_demo'
folder=root/'results_neural_denser_20261011/forward_kl'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'


def evaluate(checkpoint,out,seed):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        return json.loads((out/'summary.json').read_text())
    cmd=[sys.executable,str(root/'evaluate_kcm_neural_20261011.py'),
         '--checkpoint',str(checkpoint),'--out',str(out),'--n-per','10000',
         '--seed',str(seed),'--device','cuda:5']
    with (out/'evaluation.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((out/'summary.json').read_text())
    print(f'{out.name}: mean ESS {result["mean_ess"][0]:.5f}, min {result["min_ess"][0]:.5f}',flush=True)
    return result


validation=[]
base=root/'results_neural_denser_20261011/extra_training/checkpoint_1600.pt'
validation.append(evaluate(base,folder/'validation_0000',20261101))
for step in (700,1400,2100):
    checkpoint=folder/f'checkpoint_{step:04d}.pt'
    while not checkpoint.exists():time.sleep(10)
    time.sleep(2)
    validation.append(evaluate(checkpoint,folder/f'validation_{step:04d}',20261101))
best=max(validation,key=lambda record:record['mean_ess'][0])
selection={'validation':validation,'selected_checkpoint':best['checkpoint'],
    'selection':'maximum full-grid mean MH ESS/N on predeclared independent validation pool',
    'final_seeds':[20261111,20261112,20261113],
    'final_curve':'arithmetic mean of ESS/N across three independent trajectory pools',
    'bootstrap':'200 fixed-network within-anchor resamples per pool, full MH and reallocation; average replicate statistics across pools before percentiles',
    'final_target_grid':{'minimum':-1.,'maximum':1.5,'points':81}}
(folder/'selection_result.json').write_text(json.dumps(selection,indent=2))
print('SELECTED '+best['checkpoint'],flush=True)
jobs=[]
for seed in (20261111,20261112,20261113):
    out=folder/f'final_seed_{seed}'
    evaluate(Path(best['checkpoint']),out,seed)
    dense=out/'dense_ess'
    dense.mkdir(exist_ok=True)
    log=(dense/'bootstrap.log').open('w')
    cmd=[sys.executable,str(root/'kcm_ess_dense_bootstrap_20261011.py'),
        '--pool',str(out/'trajectory_pool.npz'),'--out',str(dense),
        '--n-boot','200','--workers','4','--seed',str(seed)]
    jobs.append((seed,subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT),log))
for seed,proc,log in jobs:
    result=proc.wait();log.close()
    if result:raise RuntimeError(f'bootstrap {seed} failed with {result}')
    print(f'BOOTSTRAP_COMPLETE {seed}',flush=True)
print('VALIDATION_AND_FINAL_COMPLETE',flush=True)
