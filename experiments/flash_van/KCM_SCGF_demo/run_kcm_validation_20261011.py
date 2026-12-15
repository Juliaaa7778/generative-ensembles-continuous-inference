"""Predeclared checkpoint selection and independent final evaluation."""
from pathlib import Path as _PortablePath  # repository-relative execution
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=(_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van/KCM_SCGF_demo'
out=root/'results_neural_refined_20261011'
steps=[0,130,390,780]
protocol={'steps_compared':steps,'validation_seed':20261012,
          'selection':'maximum grid-averaged MH ESS/N on independent validation pool',
          'final_seeds':[20261021,20261022,20261023],
          'n_per_anchor':2400,'n_boot':200,
          'reference_values_used_for_selection':False}
(out/'selection_protocol.json').write_text(json.dumps(protocol,indent=2))
def evaluate(checkpoint,directory,seed,n_boot=0):
    directory.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,'-u',str(root/'evaluate_kcm_neural_20261011.py'),
          '--checkpoint',str(checkpoint),'--out',str(directory),
          '--seed',str(seed),'--n-boot',str(n_boot),'--workers','8']
    with (directory/'evaluation.log').open('w') as log:
        subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    summary=json.loads((directory/'summary.json').read_text())
    print(json.dumps({'evaluation':str(directory),'mean_ess':summary['mean_ess'],
                      'min_ess':summary['min_ess']}),flush=True)
    return summary
summaries=[]
for step in steps:
    checkpoint=out/f'checkpoint_{step:04d}.pt'
    while not checkpoint.exists():time.sleep(15)
    summary=evaluate(checkpoint,out/f'validation_{step:04d}',20261012)
    summaries.append(summary)
selected=max(range(len(steps)),key=lambda i:summaries[i]['mean_ess'][0])
checkpoint=out/f'checkpoint_{steps[selected]:04d}.pt'
(out/'selection_result.json').write_text(json.dumps({
    'selected_added_steps':steps[selected],'selected_checkpoint':str(checkpoint),
    'validation_summaries':summaries,'protocol':protocol},indent=2))
print(f'Selected checkpoint {steps[selected]}',flush=True)
for seed in protocol['final_seeds']:
    evaluate(checkpoint,out/f'final_seed_{seed}',seed,200 if seed==20261021 else 0)
print('VALIDATION_AND_FINAL_EVALUATION_COMPLETE',flush=True)
