"""Train an explicit s-anchor-prefix Transformer scalar field for FA KCM."""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np, torch
SOURCE=(_PortablePath(__file__).resolve().parents[3] / "experiments")/'flash_van/KCM_SCGF_demo';sys.path.insert(0,str(SOURCE))
from neural_proposal import KCMRules,simulate,path_scores,boundary_term
from prefix_kcm_prototype_20261012 import PrefixFieldTransformer

def reverse_loss(net,rules,path,j,s):
    logq,integ=path_scores(net,rules,path,j,s)
    F=boundary_term(net,rules,path,j,s)-integ
    b=F.detach().mean()
    return F.mean()+((F.detach()-b)*logq).mean(),F.detach()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=3000);p.add_argument('--forward-steps',type=int,default=2100);p.add_argument('--batch',type=int,default=256);p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=20261012)
    a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed);dev=a.device if torch.cuda.is_available() else 'cpu'
    anchors=np.array([-1.,-.9375,-.875,-.8125,-.75,-.6875,-.625,-.5625,-.5,-.4375,-.375,-.3125,-.25,-.1875,-.125,-.0625,0.,.125,.5,1.25,1.5]);J=len(anchors);L=16;t=20.;rules=KCMRules(L,'FA',.5,dev)
    net=PrefixFieldTransformer(L,J,width=128,n_layers=2,n_heads=4,max_len=L).to(dev)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cfg=dict(model='FA',L=L,c=.5,t=t,anchors=anchors.tolist(),width=128,n_layers=2,n_heads=4,architecture='prefix_field_transformer',seed=a.seed)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=1e-5)
    hist=[];st=time.monotonic();net.train()
    for step in range(a.steps):
        j=step%J;s=float(anchors[j]);path=simulate(net,rules,torch.tensor(j,device=dev),s,t,a.batch,dev)
        loss,F=reverse_loss(net,rules,path,j,s);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        hist.append(dict(step=step+1,anchor=j,s=s,bound=float(-F.mean()/t)))
        if (step+1)%100==0: print(f'reverse {step+1}/{a.steps} {time.monotonic()-st:.0f}s',flush=True)
    ck=dict(state=net.state_dict(),anchors=anchors,args=cfg,architecture='prefix_field_transformer')
    torch.save(ck,out/'checkpoint_reverse.pt')
    # Matched importance-weighted forward-KL refinement
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=0.);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.forward_steps,eta_min=1e-5)
    for step in range(a.forward_steps):
        j=step%J;s=float(anchors[j]);path=simulate(net,rules,torch.tensor(j,device=dev),s,t,a.batch,dev)
        logq,integ=path_scores(net,rules,path,j,s);F=boundary_term(net,rules,path,j,s)-integ;w=torch.softmax(-F.detach(),dim=0);loss=-(w*logq).sum()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        hist.append(dict(step=a.steps+step+1,anchor=j,s=s,batch_ess=float(1/(w*w).sum()/a.batch)))
        if (step+1)%100==0: print(f'forward {step+1}/{a.forward_steps} {time.monotonic()-st:.0f}s',flush=True)
        if (step+1)%700==0: torch.save(dict(state=net.state_dict(),anchors=anchors,args=cfg,architecture='prefix_field_transformer',forward_kl_steps=step+1),out/f'checkpoint_forward_{step+1:04d}.pt')
    torch.save(dict(state=net.state_dict(),anchors=anchors,args=cfg,architecture='prefix_field_transformer',forward_kl_steps=a.forward_steps),out/'checkpoint_final.pt')
    (out/'history.json').write_text(json.dumps(hist));(out/'protocol.json').write_text(json.dumps(dict(architecture='explicit s-anchor prefix Transformer scalar field',reverse_steps=a.steps,forward_kl_steps=a.forward_steps,anchors=anchors.tolist(),batch=a.batch,seed=a.seed),indent=2))
if __name__=='__main__':main()
