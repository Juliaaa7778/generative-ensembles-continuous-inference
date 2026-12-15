"""Predeclared, matched-budget architecture comparison with bounded memory."""
import argparse,json,os,time,hashlib
from pathlib import Path
import numpy as np
import torch
from field_models import build
from neural_proposal import KCMRules
from bounded_training import sample_complete,bounded_backward

ANCHORS=[-1.,-.9375,-.875,-.8125,-.75,-.6875,-.625,-.5625,-.5,-.4375,-.375,-.3125,-.25,-.1875,-.125,-.0625,0.,.125,.5,1.25,1.5]
def atomic_json(file,value):
    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(file)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--architecture',choices=['mlp','prefix'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--forward-steps',type=int,default=0)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--field-chunk',type=int,default=512)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=2026101201)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    net=build(a.architecture).to(a.device)
    rules=KCMRules(16,'FA',.5,a.device)
    cfg=dict(L=16,model='FA',c=.5,t=20.,architecture=a.architecture,width=256 if a.architecture=='mlp' else 148,depth=4 if a.architecture=='mlp' else 2)
    protocol=dict(architecture=a.architecture,parameters=sum(p.numel() for p in net.parameters()),
        anchors=ANCHORS,seed=a.seed,batch=a.batch,reverse_steps=a.steps,forward_steps=a.forward_steps,
        reverse_lr=1e-3,reverse_weight_decay=1e-4,forward_lr=1e-4,forward_weight_decay=0.,
        cosine_eta_min=1e-5,gradient_clip=1.,initialization='from scratch; zero scalar output head',
        criterion='fixed final checkpoint at each training stage, no test-set selection',
        evaluation_seeds=[2026101211,2026101212,2026101213],evaluation_n_per=10000,
        mh_steps=210000,evaluation_target_points=81,bootstrap_per_pool=200,
        training_seed_replicates=1,ci_scope='fixed trained network, not uncertainty over training seeds',
        references_in_loss=False,anchor_design='same existing 21 anchors as MLP, originally informed by exact susceptibility',
        path_time=20.,L=16,field_chunk=a.field_chunk,
        inference_cache='lazy memoization of states encountered within each optimizer step, no exact field',
        attention='causal s-anchor prefix and last-token scalar readout' if a.architecture=='prefix' else None,
        source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')})
    if (a.out/'protocol.json').exists() and not a.resume:
        raise RuntimeError('Output exists, use --resume or a fresh directory')
    atomic_json(a.out/'protocol.json',protocol)
    start=time.monotonic();history=[];resume_ck=None
    if a.resume and (a.out/'latest.pt').exists():
        resume_ck=torch.load(a.out/'latest.pt',map_location=a.device,weights_only=False)
        net.load_state_dict(resume_ck['state']);history=resume_ck['history']
    for stage,steps,lr,decay in [('reverse',a.steps,1e-3,1e-4),('forward',a.forward_steps,1e-4,0.)]:
        if steps == 0: continue
        if resume_ck and resume_ck['stage']=='forward' and stage=='reverse':continue
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=decay)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1e-5)
        begin=0
        if resume_ck and resume_ck['stage']==stage:
            begin=resume_ck['completed'];opt.load_state_dict(resume_ck['optimizer']);sched.load_state_dict(resume_ck['scheduler'])
            torch.set_rng_state(resume_ck['cpu_rng'].cpu());torch.cuda.set_rng_state(resume_ck['cuda_rng'].cpu(),a.device)
            if stage == 'reverse' and steps != resume_ck['protocol']['reverse_steps']:
                for group in opt.param_groups:
                    group['lr'] = 3e-4
                    group['initial_lr'] = 3e-4
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps-begin, eta_min=1e-5)
                protocol['extension'] = dict(from_step=begin, to_step=steps, lr=3e-4, eta_min=1e-5)
                atomic_json(a.out/'protocol.json',protocol)
            resume_ck=None
        net.train()
        for step in range(begin,steps):
            tick=time.monotonic();j=step%len(ANCHORS);s=ANCHORS[j]
            torch.cuda.reset_peak_memory_stats(a.device)
            path=sample_complete(net,rules,j,s,20.,a.batch,a.device)
            opt.zero_grad(set_to_none=True)
            result=bounded_backward(net,rules,path,j,s,stage,a.field_chunk)
            grad_norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();sched.step()
            F=result['F'];w=torch.softmax(-F,0)
            record=dict(stage=stage,step=step+1,anchor=j,s=s,bound=float(-F.mean()/20.),
                batch_ess=float(1/(w*w).sum()/a.batch),gradient_norm=float(grad_norm),
                unique_states=result['unique_states'],path_steps=len(path['states']),
                seconds=time.monotonic()-tick,peak_allocated_gb=torch.cuda.max_memory_allocated(a.device)/2**30,
                peak_reserved_gb=torch.cuda.max_memory_reserved(a.device)/2**30)
            history.append(record)
            if (step+1)%21==0 or step==begin:
                atomic_json(a.out/'progress.json',dict(**record,elapsed_seconds=time.monotonic()-start,updated_unix=time.time()))
                print(json.dumps(record),flush=True)
            if (step+1)%210==0 or step+1==steps:
                ck=dict(state=net.state_dict(),args=cfg,anchors=np.array(ANCHORS),stage=stage,completed=step+1,
                    optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(a.device),history=history,protocol=protocol)
                tmp=a.out/'checkpoint.tmp';torch.save(ck,tmp);tmp.replace(a.out/'latest.pt')
                atomic_json(a.out/'history.json',history)
        torch.save(dict(state=net.state_dict(),args=cfg,anchors=np.array(ANCHORS),stage=stage,
            completed=steps,protocol=protocol),a.out/f'checkpoint_{stage}.pt')
        torch.save(dict(state=net.state_dict(),args=cfg,anchors=np.array(ANCHORS),stage=stage,
            completed=steps,protocol=protocol),a.out/f'checkpoint_{stage}_{steps:05d}.pt')
    atomic_json(a.out/'training_complete.json',dict(elapsed_seconds=time.monotonic()-start,records=len(history)))
    print('TRAINING_COMPLETE',flush=True)
if __name__=='__main__':main()
