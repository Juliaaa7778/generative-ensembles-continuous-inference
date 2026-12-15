"""Independent stage-2 pipeline. Subcommands default to CPU; GPU imports only inside gpu()."""
import os,json,argparse,time,csv
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from alpha_core import allocation,ratios,share,optimize
ROOT=Path(__file__).resolve().parents[2]
O=ROOT/'data/online_l64_m0_200'
D=ROOT/'reproduction-runs/fig3_m0_200/online'
SRC=ROOT/'experiments/flash_van'
CK=Path(os.environ.get('L64_CHECKPOINT',''))
PHYSICAL_GPU=''
SEED=2026121517; K=69; S=69000; N=4096

def cpu_guard():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE']:assert os.environ[key]=='1'
def atomic_json(path,data):
 path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,allow_nan=False,indent=2));tmp.replace(path)
def atomic_npz(path,**arrays):
 path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_name(path.stem+'.tmp'+path.suffix)
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 tmp.replace(path)
def config():
 c=json.loads((O/'selected_config.json').read_text());assert c['phase1_validated']
 c=dict(c);c.update(m0=200,gamma=0.0)
 assert c['m0']==200 and c['gamma']==0.0
 return c
def metric(lw,b,fref):
 assert len(lw)==S and np.isfinite(lw).all()
 z=logsumexp(lw);f=-(z-np.log(S))/(N*b);ess=float(np.exp(2*z-logsumexp(2*lw)))
 assert 0<ess<=S*(1+1e-9)
 return dict(f=float(f),f_ref=float(fref),f_rel=float(abs((f-fref)/fref)),ess=ess,ess_fraction=ess/S,n_eval=S)
def merge_pilot(nshards):
 cpu_guard();c=config();ep=[];qp=[];sp=[];meta=[]
 for j in range(nshards):
  with np.load(D/f'fresh_pilot_shard_{j}.npz') as z:
   ep.append(z['energy']);qp.append(z['logq']);sp.append(z['source'])
  meta.append(json.loads((D/f'pilot_metadata_shard_{j}.json').read_text()))
 source=np.concatenate(sp);order=np.argsort(source,kind='stable');en=np.concatenate(ep)[order];q=np.concatenate(qp)[order]
 assert np.array_equal(np.bincount(source,minlength=K),np.full(K,c['m0']))
 assert q.shape==(K*c['m0'],K)
 path=D/'fresh_pilot.npz'
 if path.exists():
  with np.load(path) as z:np.testing.assert_array_equal(z['energy'],en);np.testing.assert_array_equal(z['logq'],q)
 else:atomic_npz(path,energy=en,logq=q)
 atomic_json(D/'pilot_metadata.json',dict(m0=c['m0'],K=K,nshards=nshards,shards=meta,source='one fixed pilot, disjoint proposal strata generated on two GPUs then joined in source order',parallel_wall_seconds=max(x['wall_seconds'] for x in meta)))

def fresh_weights():
 cpu_guard();c=config();m=c['m0'];gamma=c['gamma'];ref=np.load(O/'reference.npz')
 with np.load(D/'fresh_pilot.npz') as z: pe=z['energy'].reshape(K,m);lq=z['logq'].reshape(K,m,K)
 pr,pu=ratios(lq);aall=[];counts=[];diag=[]
 for i,b in enumerate(ref['beta']):
  lw=-b*pe-pu;ash=share(lw);ao,md=optimize(pr,lw,ash,maxiter=100,tol=0.0);a=(1-gamma)*ao+gamma*ash
  aall.append(a);counts.append(allocation(a,S));diag.append(dict(target=i,**md))
 atomic_npz(D/'fresh_allocation.npz',alpha=np.array(aall),counts=np.array(counts),beta=ref['beta'])
 atomic_json(D/'fresh_optimization.json',dict(m0=m,gamma=gamma,targets=100,diagnostics=diag,pilot_shared_across_targets=True))

def gpu(mode,shard=0,nshards=1):
 assert PHYSICAL_GPU and os.environ.get('CUDA_VISIBLE_DEVICES')==PHYSICAL_GPU
 import torch,sys
 sys.path.insert(0,str(SRC))
 from build_sample_pool_ddp import SamplePoolBuilder
 from model_ising import unpatch
 from hamiltonian_ising import IsingHamiltonian
 import attention,model_ising,flash_ar
 import torch.nn.functional as F
 def sdpa_attention(q,k,v,causal):
  qh,kh,vh=(x.transpose(1,2).half() for x in (q,k,v))
  out=F.scaled_dot_product_attention(qh,kh,vh,is_causal=causal)
  return out.transpose(1,2).half().float()
 def sdpa_kvcache(q,k_cache,v_cache,k,v,cache_seqlens,causal):
  t=int(cache_seqlens[0].item())
  assert bool(torch.all(cache_seqlens==t))
  k_cache[:,t:t+1].copy_(k);v_cache[:,t:t+1].copy_(v)
  qh=q.transpose(1,2);kh=k_cache[:,:t+1].transpose(1,2);vh=v_cache[:,:t+1].transpose(1,2)
  out=F.scaled_dot_product_attention(qh,kh,vh,is_causal=False)
  return out.transpose(1,2).to(q.dtype)
 attention.FLASH_ATTN_AVAILABLE=True;attention.flash_attn_func=sdpa_attention
 model_ising.FLASH_ATTN_KV_AVAILABLE=True;model_ising.flash_attn_with_kvcache=sdpa_kvcache
 flash_ar.FLASH_ATTN_KV_AVAILABLE=True;flash_ar.flash_attn_with_kvcache=sdpa_kvcache
 c=config();D.mkdir(exist_ok=True);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 device=torch.device('cuda:0');torch.manual_seed(SEED)
 builder=SamplePoolBuilder(str(CK),device='cuda:0',boundary='OBC',z2=True,L=64)
 model,cfg=builder.load_model();assert len(builder.betas)==K and cfg['L']==64
 # Validate the cached single-token path against teacher-forced evaluation.
 n_trial=3
 test_tokens=torch.randint(model.M,(n_trial,model.n),device=device);conditions=torch.arange(n_trial,device=device)
 expected=model._forward(test_tokens[:,:-1],conditions)[0]
 kc=[torch.zeros(n_trial,model.n+1,model.n_heads,model.d_model//model.n_heads,device=device,dtype=model.dtype) for _ in range(model.n_layers)]
 vc=[torch.zeros_like(x) for x in kc];seq_lens=torch.zeros(n_trial,dtype=torch.int32,device=device)
 pos=model.pos_emb(torch.arange(model.n,device=device));stream=[]
 for step in range(model.n):
  token=model.wbe(conditions) if step==0 else model.fc_in(test_tokens[:,step-1])
  h=torch.cat([token,pos[step].expand(n_trial,-1)],-1).unsqueeze(1)
  stream.append(model.fc_out(model._process_layers_with_cache(h,kc,vc,seq_lens)));seq_lens+=1
 actual=torch.cat(stream,dim=1);delta=(actual-expected).abs()
 prefix_check={'max_abs_logit_delta':float(delta.max()),'mean_abs_logit_delta':float(delta.mean()),'attention_backend':'torch_sdpa_fp16_boundary'}
 assert prefix_check['max_abs_logit_delta']<0.12 and prefix_check['mean_abs_logit_delta']<0.01,prefix_check
 ham=IsingHamiltonian(64,device=device,boundary='OBC')
 @torch.inference_mode()
 def sample(counts,batch):
  labels=torch.repeat_interleave(torch.arange(len(counts),device=device),torch.as_tensor(counts,device=device))
  chunks=[]
  for pos in range(0,len(labels),batch):
   idx=labels[pos:pos+batch]
   tokens=builder.model.sample(len(idx),idx)
   chunks.append(builder._z2_sample(tokens,len(idx)))
  tokens=torch.cat(chunks);assert len(tokens)==int(np.sum(counts))
  return tokens
 @torch.inference_mode()
 def likelihood(tokens,anchors,batch):
  out=np.empty((len(tokens),len(anchors)),dtype=np.float64)
  for j,k in enumerate(anchors):
   for pos in range(0,len(tokens),batch):
    tok=tokens[pos:pos+batch]
    idx=torch.full((len(tok),),int(k),dtype=torch.long,device=device)
    out[pos:pos+len(tok),j]=builder._z2_log_prob(tok,idx).double().cpu().numpy()
  return out
 @torch.inference_mode()
 def energies(tokens):
  spins=unpatch(tokens,64,2)*2-1
  return ham.energy(spins).double().cpu().numpy()
 def timed(fn,*args):
  torch.cuda.synchronize(device);start=time.perf_counter();value=fn(*args);torch.cuda.synchronize(device)
  return value,(time.perf_counter()-start)*1000
 warm,_=timed(sample,allocation(np.full(K,1/K),70),1000)
 likelihood(warm,[0,34,68],512);energies(warm);del warm
 if mode=='pilot':
  path=D/f'fresh_pilot_shard_{shard}.npz'
  counts=np.array([c['m0'] if k%nshards==shard else 0 for k in range(K)])
  if path.exists():
   with np.load(path) as z:
    assert z['energy'].size==sum(counts) and np.array_equal(z['counts'],counts)
   return
  torch.manual_seed(SEED+1000+shard);start=time.perf_counter()
  tok,g=timed(sample,counts,1000)
  logq,l=timed(likelihood,tok,range(K),512);en,o=timed(energies,tok)
  tmp=D/f'fresh_pilot_shard_{shard}.tmp.npz'
  with tmp.open('wb') as f:np.savez_compressed(f,energy=en,logq=logq,counts=counts,source=np.repeat(np.arange(K),counts))
  tmp.replace(path)
  atomic_json(D/f'pilot_metadata_shard_{shard}.json',dict(m0=c['m0'],K=K,seed=SEED+1000+shard,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],wall_seconds=time.perf_counter()-start,generation_ms=g,likelihood_ms=l,energy_ms=o,model_config=cfg,attention=prefix_check,source='new independent frozen-model samples, never used for evaluation',shard=shard,nshards=nshards))
  print('PILOT SHARD SAVED',shard,'samples',int(sum(counts)),flush=True)
  return
 with np.load(D/'fresh_allocation.npz') as z:ct=z['counts'];alph=z['alpha']
 ref=np.load(O/'reference.npz')
 (D/'targets').mkdir(exist_ok=True)
 for i in range(shard,100,nshards):
  dest=D/'targets'/f'target_{i:03d}.json'
  if dest.exists():continue
  counts=ct[i];assert counts.sum()==S;active=np.flatnonzero(counts);b=float(ref['beta'][i])
  torch.manual_seed(SEED+100000+i);start=time.perf_counter()
  tok,g=timed(sample,counts,1000);en,om=timed(energies,tok)
  qa,l=timed(likelihood,tok,active,512)
  lm=logsumexp(qa+np.log(counts[active]/S)[None,:],axis=1);lw=-b*en-lm
  result=metric(lw,b,ref['f'][i])
  atomic_npz(D/'targets'/f'weights_{i:03d}.npz',logw=lw,counts=counts,alpha=alph[i],actual_alpha=counts/S)
  atomic_json(dest,dict(target=i,beta=b,method='TA-MIS',active=len(active),**result,counts=counts.tolist(),generation_ms=g,likelihood_ms=l,energy_ms=om,elapsed_seconds=time.perf_counter()-start,seed=SEED+100000+i,attention=prefix_check,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))
  print('SAVED',i,result,flush=True)
  del tok,qa,lw,en

def bootstrap():
 cpu_guard();ref=np.load(O/'reference.npz');rows=[]
 for i,b in enumerate(ref['beta']):
  row=json.loads((D/'targets'/f'target_{i:03d}.json').read_text());dest=D/'targets'/f'bootstrap_{i:03d}.npz'
  if not dest.exists():
   with np.load(D/'targets'/f'weights_{i:03d}.npz') as z:lw=z['logw'];counts=z['counts']
   rng=np.random.default_rng(SEED+200000+i);top=lw.max();w=np.exp(lw-top);tot=np.zeros(400);off=0
   for n in counts:
    n=int(n)
    if n:
     for st in range(0,400,20):tot[st:st+20]+=w[off+rng.integers(0,n,size=(20,n))].sum(axis=1)
    off+=n
   assert off==S
   f=-(np.log(tot/S)+top)/(N*b);err=abs((f-ref['f'][i])/ref['f'][i]);ci=np.quantile(err,[.025,.975])
   atomic_npz(dest,f=f,relative_error=err,error_ci=ci,nboot=400)
  with np.load(dest) as z:row['error_ci_low']=float(z['error_ci'][0]);row['error_ci_high']=float(z['error_ci'][1])
  rows.append(row)
 # Writes only this new experiment directory, not historical tables.
 with (D/'online_ta_100.csv').open('w',newline='') as f:
  wr=csv.DictWriter(f,list(rows[0]));wr.writeheader();wr.writerows(rows)
 atomic_json(D/'online_validation.json',dict(complete_targets=len(rows),bootstrap_per_target=400,budget=S,paired_denominators_equal=all(x['n_eval']==S for x in rows),ess_upper_bound_ok=all(x['ess_fraction']<=1+1e-9 for x in rows),fresh_pilot_excluded=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['weights','pilot','mergepilot','sample','bootstrap'])
 p.add_argument('--shard',type=int,default=0);p.add_argument('--nshards',type=int,default=1)
 p.add_argument('--data-dir',type=Path,default=O);p.add_argument('--output-dir',type=Path,default=D)
 p.add_argument('--checkpoint',type=Path,default=CK);p.add_argument('--code-root',type=Path,default=SRC)
 p.add_argument('--physical-gpu',default='');a=p.parse_args()
 O=a.data_dir.resolve();D=a.output_dir.resolve();SRC=a.code_root.resolve()
 CK=a.checkpoint.resolve() if str(a.checkpoint) else Path();PHYSICAL_GPU=a.physical_gpu
 if a.mode in ['pilot','sample']:
  assert CK.is_file(),f'checkpoint not found: {CK}'
  assert PHYSICAL_GPU and os.environ.get('CUDA_VISIBLE_DEVICES')==PHYSICAL_GPU
 if a.mode=='weights':fresh_weights()
 elif a.mode=='mergepilot':merge_pilot(a.nshards)
 elif a.mode=='bootstrap':bootstrap()
 else:gpu(a.mode,a.shard,a.nshards)
