"""Ensemble proposals and MH-adaptive MIS with explicit component provenance.

A component is (network seed/checkpoint, anchor index). Pilot and evaluation
pools are independent. The main stratified estimator is the conditional mean
of source-matched resampling, removing its extra resampling noise. The original
resampled estimator is also reported separately, never substituted silently.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.special import logsumexp


def mixture_log_prob(logq,weights):
    logq=np.asarray(logq,dtype=np.float64); weights=np.asarray(weights,dtype=np.float64)
    if logq.ndim!=2 or logq.shape[1]!=len(weights) or np.any(weights<0) or not np.isclose(weights.sum(),1.):
        raise ValueError('invalid normalized mixture weights')
    lw=np.full_like(weights,-np.inf); positive=weights>0; lw[positive]=np.log(weights[positive])
    return logsumexp(logq+lw,axis=1)


def validate_pool(pool):
    n,k=pool['logq'].shape
    if pool['energy'].shape!=(n,) or pool['source'].shape!=(n,): raise ValueError('invalid pool shapes')
    if not np.all(np.isfinite(pool['energy'])) or not np.all(np.isfinite(pool['logq'])):
        raise ValueError('pool contains nonfinite energies or log probabilities')
    counts=np.bincount(pool['source'].astype(int),minlength=k)
    if len(counts)!=k or np.any(counts==0): raise ValueError('each component requires samples')
    return counts


def mh_alpha(pool,beta,steps,rng,burnin=2000):
    if steps<1 or burnin<0: raise ValueError('invalid MH length')
    counts=validate_pool(pool); k=len(counts); n=len(pool['energy'])
    rho=counts/counts.sum()
    lq=mixture_log_prob(pool['logq'],rho)
    # Subtract a common reference for stability; MH only needs ratios.
    lw=-beta*(pool['energy']-pool['energy'].min())-lq
    current=int(rng.integers(n)); occupancy=np.zeros(k,dtype=np.int64); accepted=0
    proposals=rng.integers(n,size=steps+burnin)
    logu=np.log(np.maximum(rng.random(steps+burnin),np.finfo(float).tiny))
    for i,prop in enumerate(proposals):
        accept=logu[i]<min(0.,lw[prop]-lw[current])
        if accept: current=int(prop)
        if i>=burnin:
            occupancy[int(pool['source'][current])]+=1
            accepted+=int(accept)
    return occupancy/steps,occupancy,accepted/steps


def stratified_estimate(pool,beta,alpha):
    counts=validate_pool(pool); alpha=np.asarray(alpha,float)
    lq=mixture_log_prob(pool['logq'],alpha)
    shift=float(pool['energy'].min())
    lw=-beta*(pool['energy']-shift)-lq
    scale=float(lw.max()); zscaled=np.exp(lw-scale)
    terms=[]; var=0.; coeff=np.zeros(len(lw))
    for k,nk in enumerate(counts):
        mask=pool['source']==k; z=zscaled[mask]
        terms.append(alpha[k]*z.mean())
        if nk>1: var+=alpha[k]**2*z.var(ddof=1)/nk
        coeff[mask]=alpha[k]/nk
    mean=float(sum(terms))
    logz=-beta*shift+scale+np.log(mean)
    contributions=coeff*zscaled
    ess=float(contributions.sum()**2/np.sum(contributions**2))
    return {'logZ':float(logz),'F':float(-logz/beta),
            'logZ_se_conditional':float(np.sqrt(var)/mean),'nominal_ess':ess,
            'n_actual_samples':len(lw)}


def resampled_estimate(pool,beta,occupancy,rng):
    counts=validate_pool(pool); occupancy=np.asarray(occupancy,dtype=np.int64)
    if occupancy.shape!=counts.shape or np.any(occupancy<0) or occupancy.sum()==0:
        raise ValueError('invalid resampling allocation')
    alpha=occupancy/occupancy.sum(); selected=[]
    for k,ndraw in enumerate(occupancy):
        if ndraw:
            idx=np.flatnonzero(pool['source']==k)
            selected.append(rng.choice(idx,size=int(ndraw),replace=ndraw>len(idx)))
    ids=np.concatenate(selected); energy=pool['energy'][ids]
    lq=mixture_log_prob(pool['logq'][ids],alpha)
    lw=-beta*(energy-energy.min())-lq
    lsum=logsumexp(lw); logz=-beta*energy.min()+lsum-np.log(len(ids))
    norm=np.exp(lw-lsum)
    return {'logZ':float(logz),'F':float(-logz/beta),'nominal_ess':float(1/(norm@norm)),
            'n_resampled_entries':len(ids),'unique_pool_entries':int(len(np.unique(ids)))}


def proposal_digest(checkpoints,anchors,instance_hash):
    h=hashlib.sha256(instance_hash.encode())
    for path in checkpoints:
        with open(path,'rb') as f:
            for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    h.update(json.dumps(anchors).encode())
    return h.hexdigest()


def build_pool(instance_path,checkpoints,samples_per_component,out,seed,device='cuda:0',batch=1024):
    import torch
    from wpe_van.physics import WPE
    from wpe_van.model import load_model
    from wpe_van.training import configure_torch
    configure_torch()
    ins=WPE.load(instance_path)
    models=[]; metadata=[]; components=[]; beta_lists=[]
    for mi,path in enumerate(checkpoints):
        model,ckpt=load_model(path,device,ins.digest)
        if model.config.n!=ins.n: raise ValueError('model N mismatch')
        models.append(model); beta_lists.append(ckpt['betas'])
        metadata.append({'checkpoint':str(Path(path).resolve()),'seed':ckpt['model_seed'],'step':ckpt['step']})
        for bi,beta in enumerate(ckpt['betas']): components.append((mi,bi,beta))
    gen=torch.Generator(device=device).manual_seed(seed)
    k=len(components); size=k*samples_per_component
    bits=np.empty((size,ins.n),dtype=np.int8)
    source=np.repeat(np.arange(k,dtype=np.int32),samples_per_component)
    with torch.no_grad():
        for j,(mi,bi,beta) in enumerate(components):
            for lo in range(0,samples_per_component,batch):
                bs=min(batch,samples_per_component-lo)
                idx=torch.full((bs,),bi,device=device,dtype=torch.long)
                x=models[mi].sample(idx,generator=gen)
                begin=j*samples_per_component+lo
                bits[begin:begin+bs]=x.cpu().numpy()
            print(f'pool seed={seed}: sampled component {j+1}/{k}',flush=True)
        logq=np.empty((size,k),dtype=np.float64)
        for lo in range(0,size,batch):
            hi=min(lo+batch,size); x=torch.tensor(bits[lo:hi],device=device,dtype=torch.long)
            for j,(mi,bi,beta) in enumerate(components):
                idx=torch.full((hi-lo,),bi,device=device,dtype=torch.long)
                logq[lo:hi,j]=models[mi].log_prob(x,idx).double().cpu().numpy()
    pool={'bits':bits,'source':source,'logq':logq,'energy':ins.energy(bits),
          'instance_hash':np.array(ins.digest),'proposal_hash':np.array(proposal_digest(checkpoints,beta_lists,ins.digest)),
          'seed':np.array(seed),'n':np.array(ins.n),'components':np.array(json.dumps(components)),
          'models':np.array(json.dumps(metadata))}
    validate_pool(pool)
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    np.savez(out,**pool)
    return pool


def load_pool(path):
    with np.load(path,allow_pickle=False) as f: pool={k:f[k] for k in f.files}
    validate_pool(pool)
    return pool


def evaluate_pools(pilot_path,eval_path,exact_path,betas,out,mh_steps=50000,burnin=2000,seed=123):
    from wpe_van.physics import exact_thermo
    pilot=load_pool(pilot_path); ev=load_pool(eval_path)
    if Path(pilot_path).resolve()==Path(eval_path).resolve() or int(pilot['seed'])==int(ev['seed']):
        raise ValueError('pilot and evaluation pools require different draws/seeds')
    for key in ['instance_hash','proposal_hash','components']:
        if str(pilot[key])!=str(ev[key]): raise ValueError(f'pool {key} mismatch')
    with np.load(exact_path) as ref:
        if str(ref['instance_hash'])!=str(ev['instance_hash']): raise ValueError('reference instance mismatch')
        delta=ref['delta']; e0=float(ref['e0']); n=int(ref['n'])
    rng=np.random.default_rng(seed); k=ev['logq'].shape[1]; rows=[]; alphas=[]
    for bi,beta in enumerate(betas):
        alpha,counts,acc=mh_alpha(pilot,beta,mh_steps,rng,burnin)
        adaptive=stratified_estimate(ev,beta,alpha)
        uniform=stratified_estimate(ev,beta,np.ones(k)/k)
        resampled=resampled_estimate(ev,beta,counts,rng)
        exact=exact_thermo(delta,e0,n,beta)
        f=exact['F']
        row={'beta':float(beta),'exact_F':f,'exact_f':f/n,
             'amis_F':adaptive['F'],'amis_f':adaptive['F']/n,
             'amis_relerr':abs(adaptive['F']-f)/abs(f),
             'uniform_relerr':abs(uniform['F']-f)/abs(f),
             'resampled_relerr':abs(resampled['F']-f)/abs(f),
             'amis_F_se_conditional':adaptive['logZ_se_conditional']/beta,
             'amis_ess_nominal':adaptive['nominal_ess'],
             'resampled_unique_entries':resampled['unique_pool_entries'],
             'mh_acceptance':acc,'n_eval_samples':len(ev['energy'])}
        rows.append(row); alphas.append(alpha.tolist())
        if bi%10==0: print(json.dumps(row),flush=True)
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    keys=list(rows[0]); np.savetxt(out,[[r[k] for k in keys] for r in rows],delimiter=',',header=','.join(keys),comments='')
    info={'instance_hash':str(ev['instance_hash']),'proposal_hash':str(ev['proposal_hash']),
          'pilot_seed':int(pilot['seed']),'eval_seed':int(ev['seed']),'mh_seed':seed,'mh_steps':mh_steps,
          'burnin':burnin,'independent_pilot':True,'estimator':'MH-adaptive stratified MIS; source-matched resampling also reported',
          'se_note':'conditional on trained networks and pilot alpha; does not include training or pilot uncertainty',
          'max_relerr':float(max(r['amis_relerr'] for r in rows)),
          'median_relerr':float(np.median([r['amis_relerr'] for r in rows])),
          'max_uniform_relerr':float(max(r['uniform_relerr'] for r in rows)),
          'max_resampled_relerr':float(max(r['resampled_relerr'] for r in rows)),
          'alphas':alphas,'components':json.loads(str(ev['components']))}
    out.with_suffix('.json').write_text(json.dumps(info,indent=2))
    return info
