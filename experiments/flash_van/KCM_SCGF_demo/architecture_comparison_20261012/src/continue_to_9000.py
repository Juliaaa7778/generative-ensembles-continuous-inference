"""Extend matched pure variational training from 6000 to 9000 and validate."""
import argparse,os,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--architecture',required=True);p.add_argument('--gpu',required=True);a=p.parse_args()
root=Path(__file__).resolve().parent.parent;out=root/(a.architecture+'_seed_2026101201')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
while not (out/'checkpoint_reverse_06000.pt').exists():
    time.sleep(15)
for steps in (9000,):
    checkpoint=out/f'checkpoint_reverse_{steps:05d}.pt'
    if steps==9000:
        with (out/'extension_9000.log').open('w') as log:
            subprocess.run([sys.executable,str(root/'src/train_matched.py'),'--architecture',a.architecture,
                '--out',str(out),'--resume','--steps','9000','--forward-steps','0'],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    evalout=out/f'validation_{steps:05d}'
    if not (evalout/'summary.json').exists():
        with (out/f'validation_{steps:05d}.log').open('w') as log:
            subprocess.run([sys.executable,str(root/'src/evaluate_architecture.py'),
                '--checkpoint',str(checkpoint),'--out',str(evalout),'--n-per','2000',
                '--seed','2026101209','--device','cuda:0'],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    print(json.dumps({'step':steps,'validation':json.loads((evalout/'summary.json').read_text())}),flush=True)
(out/'round_9000_ready.json').write_text(json.dumps({'status':'ready for convergence review','forward_steps':0}))
