"""Staged scientific recipes. Print commands by default; --execute runs them."""
from pathlib import Path
import argparse,json,os,shlex,subprocess,sys,datetime
ROOT=Path(__file__).resolve().parents[1]
recipes=json.loads((ROOT/'configs/pipeline.json').read_text())
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('experiment',choices=sorted(recipes))
p.add_argument('stage',choices=['prepare','train','pool','reference','evaluate','bootstrap'])
p.add_argument('--gpu',type=int,default=0)
p.add_argument('--workers',type=int,default=4)
p.add_argument('--execute',action='store_true')
a=p.parse_args()
jobs=recipes[a.experiment].get(a.stage,[])
if not jobs:p.error(f'No {a.stage} stage for {a.experiment}; available: {list(recipes[a.experiment])}')
settings=dict(root=str(ROOT),python=sys.executable,gpu=a.gpu,workers=a.workers)
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg')
for j in jobs:
 cwd=ROOT/j['cwd'];cmd=[str(v).format(**settings) for v in j['argv']]
 script=Path(cmd[1]);script=script if script.is_absolute() else cwd/script
 if not script.is_file():raise SystemExit(f'Missing entry point: {script}')
 print(f'cd {shlex.quote(str(cwd))}\n{shlex.join(cmd)}',flush=True)
 if a.execute:
  logdir=ROOT/'reproduction-runs';logdir.mkdir(exist_ok=True)
  with (logdir/'commands.jsonl').open('a') as f:
   f.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),cwd=str(cwd),command=cmd))+'\n')
  subprocess.run(cmd,cwd=cwd,env=env,check=True)
