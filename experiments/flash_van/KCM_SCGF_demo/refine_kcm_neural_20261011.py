"""Continue the author's variational training without altering source files."""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

SOURCE = (_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van/KCM_SCGF_demo'
sys.path.insert(0,str(SOURCE))
from neural_proposal import KCMRules, LogHNet, simulate
from train_neural import variational_loss

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--steps',type=int,default=780)
    ap.add_argument('--batch',type=int,default=128)
    ap.add_argument('--lr',type=float,default=2e-4)
    ap.add_argument('--seed',type=int,default=20261011)
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    checkpoint=SOURCE/'results_neural_L16/net_FA_L16_c0.5_t20.0.pt'
    ck=torch.load(checkpoint,map_location='cuda:0',weights_only=False)
    config=ck['args']; anchors=np.array(ck['anchors'])
    rules=KCMRules(config['L'],config['model'],config['c'],'cuda:0')
    net=LogHNet(config['L'],len(anchors),config['width'],config['depth']).to('cuda:0')
    net.load_state_dict(ck['state'])
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=1e-5)
    hist=[]; start=time.monotonic()
    def save(step):
        record={'state':net.state_dict(),'anchors':anchors,'args':config,
                'refinement':vars(args),'added_steps':step,'original_checkpoint':str(checkpoint)}
        temporary=out/f'checkpoint_{step:04d}.pt.tmp'
        torch.save(record,temporary)
        os.replace(temporary,out/f'checkpoint_{step:04d}.pt')
        (out/'training_history.json').write_text(json.dumps(hist))
    save(0)
    for step in range(args.steps):
        j=step%len(anchors); s=float(anchors[j])
        net.train()
        path=simulate(net,rules,torch.tensor(j,device='cuda:0'),s,config['t'],args.batch,'cuda:0')
        assert torch.allclose(path['taus'].sum(0),torch.full_like(path['K'],config['t']),atol=2e-4)
        loss,F=variational_loss(net,rules,path,j,s)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        opt.zero_grad(set_to_none=True); loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step(); scheduler.step()
        hist.append({'step':step+1,'anchor':j,'s':s,'bound':-F.mean().item()/config['t'],
                     'F_std':F.std().item(),'grad_norm':float(norm),'seconds':time.monotonic()-start})
        if step%26==0 or (step+1)%130==0:
            print(json.dumps(hist[-1]),flush=True)
        if (step+1)%130==0 or step+1==args.steps: save(step+1)
    print('TRAINING_COMPLETE',flush=True)

if __name__=='__main__':main()
