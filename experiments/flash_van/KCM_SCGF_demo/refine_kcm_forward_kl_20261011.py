"""Importance-weighted forward-KL refinement using simulated neural paths."""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

SOURCE = (_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van/KCM_SCGF_demo'
sys.path.insert(0, str(SOURCE))
from neural_proposal import LogHNet, KCMRules, simulate, path_scores, boundary_term


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=2100)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--device',default='cuda:5')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261035)
    np.random.seed(20261035)
    ck=torch.load(a.checkpoint,map_location=a.device,weights_only=False)
    cfg=ck['args']; anchors=np.asarray(ck['anchors'])
    net=LogHNet(cfg['L'],len(anchors),cfg['width'],cfg['depth']).to(a.device)
    net.load_state_dict(ck['state'])
    rules=KCMRules(cfg['L'],cfg['model'],cfg['c'],a.device)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=0)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=1e-5)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    protocol=dict(training='self-normalized importance-weighted forward-KL',
        log_weight='-boundary + integral', exact_reference_in_training=False,
        checkpoint_steps=[700,1400,2100], validation_seed=20261101,
        validation_samples_per_anchor=10000,
        selection='largest grid-averaged MH ESS/N on validation pool',
        final_pool_seeds=[20261111,20261112,20261113])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    history=[];start=time.monotonic()
    for step in range(a.steps):
        j=step%len(anchors);s=float(anchors[j])
        path=simulate(net,rules,torch.tensor(j,device=a.device),s,cfg['t'],a.batch,a.device)
        logq,integral=path_scores(net,rules,path,j,s)
        boundary=boundary_term(net,rules,path,j,s)
        F=boundary-integral
        weights=torch.softmax(-F.detach(),dim=0)
        loss=-(weights*logq).sum()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();scheduler.step()
        history.append(dict(step=step+1,anchor=j,s=s,
            batch_ess=float(1/(weights*weights).sum()/a.batch),
            bound=float(-F.detach().mean()/cfg['t'])))
        if (step+1)%70==0:
            print(f'{step+1}/{a.steps} {time.monotonic()-start:.0f}s',flush=True)
        if (step+1)%700==0 or step+1==a.steps:
            saved=dict(ck,state=net.state_dict(),forward_kl_steps=step+1,
                parent_checkpoint=str(Path(a.checkpoint).resolve()),forward_kl_args=vars(a))
            torch.save(saved,out/f'checkpoint_{step+1:04d}.pt')
            (out/'history.json').write_text(json.dumps(history))
    print('FORWARD_KL_COMPLETE',flush=True)


if __name__=='__main__':main()
