"""Compare fresh VFE estimates for existing checkpoints, without extra training.

Used only to assess whether validation fluctuations exceed late improvements;
not for selecting an ensemble after looking at test-grid importance errors.
"""
import argparse,json
from pathlib import Path
import torch
from wpe_van.physics import WPE
from wpe_van.model import load_model
from wpe_van.training import configure_torch,evaluate_vfe

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--instance',default='runs/instance0/instance.npz')
    p.add_argument('--checkpoints',nargs='+',required=True);p.add_argument('--samples',type=int,default=65536)
    p.add_argument('--out',required=True);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();configure_torch();ins=WPE.load(a.instance);w=torch.tensor(ins.W,device=a.device,dtype=torch.float64)
    results=[]
    for path in a.checkpoints:
        m,c=load_model(path,a.device,ins.digest)
        rows=evaluate_vfe(m,w,ins.e0,c['betas'],samples=a.samples,seed=918273)
        results.append({'path':path,'step':c['step'],'rows':rows})
    Path(a.out).write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
