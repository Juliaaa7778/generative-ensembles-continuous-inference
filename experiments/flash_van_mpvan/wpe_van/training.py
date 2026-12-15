"""On-policy REINFORCE training; no exact samples or exact probabilities in updates."""
from dataclasses import dataclass,asdict
from pathlib import Path
import json,time,math,random
import numpy as np
import torch
from wpe_van.physics import WPE
from wpe_van.model import WPEModel,ModelConfig,checkpoint_payload


@dataclass
class TrainConfig:
    steps:int=10000
    anneal_steps:int=3000
    start_beta:float=.25
    batch_per_anchor:int=256
    lr:float=.001
    min_lr:float=.00005
    clip_grad:float=1.
    eval_every:int=500
    eval_samples:int=8192
    log_every:int=100
    early_stop:bool=True
    patience:int=8
    min_post_anneal:int=3000
    device:str='cuda:0'
    seed:int=11


def configure_torch():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')


def anneal_factor(step,cfg,betas):
    if cfg.anneal_steps<=0: return 1.
    initial=min(1.,cfg.start_beta/min(betas))
    progress=min(max((step-1)/max(cfg.anneal_steps-1,1),0.),1.)
    return math.exp(math.log(initial)*(1-progress))


def energy_torch(bits,w,e0):
    s=bits.to(torch.float64)*2-1
    return ((s@w)**2).sum(-1)/(2*bits.shape[-1])+e0


def reinforce_loss(logq,energy,beta,k,batch):
    """Unbiased leave-one-out per-anchor baseline, given iid ancestral samples."""
    if batch<2: raise ValueError('leave-one-out baseline needs batch >= 2')
    value=(beta*energy+logq.detach()).reshape(k,batch)
    advantage=(value-value.mean(1,keepdim=True))*batch/(batch-1)
    return (logq.reshape(k,batch)*advantage.detach().to(logq.dtype)).mean()


@torch.no_grad()
def evaluate_vfe(model,w,e0,betas,samples=8192,batch=1024,seed=12345):
    gen=torch.Generator(device=model.device).manual_seed(seed)
    rows=[]
    for k,beta in enumerate(betas):
        values=[]
        for lo in range(0,samples,batch):
            size=min(batch,samples-lo)
            idx=torch.full((size,),k,device=model.device,dtype=torch.long)
            x=model.sample(idx,generator=gen)
            e=energy_torch(x,w,e0)
            lq=model.log_prob(x,idx).double()
            values.append(((e+lq/beta)/model.config.n).cpu().numpy())
        a=np.concatenate(values)
        rows.append({'beta':float(beta),'f_vfe':float(a.mean()),'se':float(a.std(ddof=1)/np.sqrt(len(a)))})
    return rows


def train(instance_path,betas,out,model_config,train_config,initial_checkpoint=None):
    cfg=train_config
    if cfg.steps<1 or cfg.batch_per_anchor<2 or cfg.eval_every<1:
        raise ValueError('invalid training configuration')
    configure_torch()
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'final.pt').exists(): raise FileExistsError(f'{out}/final.pt exists; choose a new run directory')
    ins=WPE.load(instance_path)
    if model_config.n!=ins.n or model_config.beta_bins!=len(betas):
        raise ValueError('model dimensions disagree with physics/anchors')
    model=WPEModel(model_config).to(cfg.device)
    if initial_checkpoint is not None:
        from wpe_van.model import load_model
        loaded,parent=load_model(initial_checkpoint,cfg.device,ins.digest)
        if loaded.config!=model_config or list(parent['betas'])!=list(betas):
            raise ValueError('fine-tuning checkpoint configuration disagrees')
        model=loaded
    w=torch.tensor(ins.W,device=cfg.device,dtype=torch.float64)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg.lr)
    idx=torch.arange(len(betas),device=cfg.device).repeat_interleave(cfg.batch_per_anchor)
    beta=torch.tensor(betas,device=cfg.device,dtype=torch.float64)[idx]
    setup={'model':model_config.to_dict(),'train':asdict(cfg),'betas':list(betas),
           'instance_hash':ins.digest,'parameters':model.parameter_count,
           'torch':torch.__version__,'cuda':torch.version.cuda,
           'physical_gpu_visibility':__import__('os').environ.get('CUDA_VISIBLE_DEVICES','unset')}
    if initial_checkpoint is not None:
        setup['initial_checkpoint']=str(Path(initial_checkpoint).resolve())
        setup['optimizer_restarted']=True
        setup['parent_step']=parent['step']
    (out/'config.json').write_text(json.dumps(setup,indent=2))
    best=float('inf'); best_step=0; stale=0; stable_best=float('inf'); eval_records=[]
    start=time.perf_counter(); train_seconds=0.; step_times=[]
    with (out/'history.jsonl').open('w',buffering=1) as log:
        for step in range(1,cfg.steps+1):
            t=time.perf_counter()
            model.train()
            factor=anneal_factor(step,cfg,betas)
            progress=max(0.,(step-cfg.anneal_steps)/max(1,cfg.steps-cfg.anneal_steps))
            lr=cfg.min_lr+(cfg.lr-cfg.min_lr)*.5*(1+math.cos(math.pi*progress))
            for pg in optimizer.param_groups: pg['lr']=lr
            x=model.sample(idx)
            logq=model.log_prob(x,idx)
            e=energy_torch(x,w,ins.e0)
            loss=reinforce_loss(logq,e,beta*factor,len(betas),cfg.batch_per_anchor)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.clip_grad)
            if not torch.isfinite(loss) or not torch.isfinite(grad):
                raise FloatingPointError(f'nonfinite loss/gradient at step {step}')
            optimizer.step()
            if model.device.type=='cuda': torch.cuda.synchronize(model.device)
            elapsed=time.perf_counter()-t
            train_seconds+=elapsed; step_times.append(elapsed)
            if step==1 or step%cfg.log_every==0:
                row={'kind':'train','step':step,'anneal_factor':factor,'lr':lr,
                     'objective_per_spin':float((beta*factor*e+logq.detach()).mean()/ins.n),
                     'grad_norm':float(grad),'seconds_per_step_recent':float(np.mean(step_times[-100:])),
                     'elapsed_seconds':time.perf_counter()-start}
                log.write(json.dumps(row)+'\n'); print(json.dumps(row),flush=True)
            if step%cfg.eval_every==0 or step==cfg.steps:
                model.eval()
                rows=evaluate_vfe(model,w,ins.e0,betas,cfg.eval_samples,seed=100000+cfg.seed+step)
                score=float(np.mean([r['f_vfe'] for r in rows]))
                se=float(np.sqrt(sum(r['se']**2 for r in rows))/len(rows))
                valid=factor>=1.-1e-12
                er={'kind':'eval','step':step,'final_temperature':valid,'score':score,'score_se':se,
                    'anchors':rows,'elapsed_seconds':time.perf_counter()-start}
                eval_records.append(er); log.write(json.dumps(er)+'\n'); print(json.dumps(er),flush=True)
                payload=checkpoint_payload(model,betas,ins.digest,step=step,train_config=asdict(cfg),
                                           model_seed=cfg.seed,optimizer=optimizer.state_dict(),
                                           initial_checkpoint=setup.get('initial_checkpoint'))
                torch.save(payload,out/'latest.pt')
                if valid:
                    if score<best:
                        best=score; best_step=step; torch.save(payload,out/'best.pt')
                    if score<stable_best-max(2*se,1e-7):
                        stable_best=score; stale=0
                    else: stale+=1
                    if cfg.early_stop and step>=cfg.anneal_steps+cfg.min_post_anneal and stale>=cfg.patience:
                        print(f'PLATEAU_STOP step={step}; validation plateau is not a proof of global convergence',flush=True)
                        break
        torch.save(checkpoint_payload(model,betas,ins.digest,step=step,train_config=asdict(cfg),
                                      model_seed=cfg.seed,optimizer=optimizer.state_dict(),
                                      initial_checkpoint=setup.get('initial_checkpoint')),out/'final.pt')
    if model.device.type=='cuda': torch.cuda.synchronize(model.device)
    summary={'completed_steps':step,'parameters':model.parameter_count,'best_step':best_step,
             'best_validation_score':best if np.isfinite(best) else None,
             'wall_seconds':time.perf_counter()-start,'training_seconds':train_seconds,
             'median_step_seconds':float(np.median(step_times[5:] or step_times)),
             'plateau_stopped':step<cfg.steps,'global_convergence_claim':False,
             'evaluation_history':eval_records}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary
