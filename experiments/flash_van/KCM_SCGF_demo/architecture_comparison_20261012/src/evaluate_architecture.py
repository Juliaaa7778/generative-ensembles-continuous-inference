"""Frozen neural proposal evaluation, with exact path likelihoods and MH reallocation.

For L16 evaluation only, memoize the learned field on all 32768 configurations.
No exact Doob field or spectral reference enters the field or trajectory sampler.
Training remains the author's trajectory-based, non-enumerating implementation.
"""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.special import logsumexp

SOURCE=(_PortablePath(__file__).resolve().parents[5] / "experiments")/'flash_van/KCM_SCGF_demo'
sys.path.insert(0,str(SOURCE))
from neural_proposal import LogHNet, KCMRules, simulate, path_logq
from field_models import build
from bounded_training import LazyFieldCache

K=LP0=G=ORIGIN=LQU=SG=LIB=None
PER=J=M=0
SEED=20261011

def learned_tables(checkpoint, device):
    ck=torch.load(checkpoint,map_location=device,weights_only=False)
    config=ck['args']; anchors=np.array(ck['anchors'])
    net=build(config['architecture'],config['L'],len(anchors)).to(device).double()
    net.load_state_dict(ck['state']);net.eval()
    N=1<<(config['L']-1)
    states=np.column_stack((np.ones(N),
        (np.arange(N)[:,None]>>np.arange(config['L']-1))&1)).astype(np.float64)
    lh=np.empty((N,len(anchors)))
    with torch.no_grad():
        for j in range(len(anchors)):
            for start in range(0,N,512):
                x=torch.tensor(states[start:start+512],device=device)
                ai=torch.full((len(x),),j,device=device,dtype=torch.long)
                lh[start:start+len(x),j]=net(x,ai).cpu().numpy()
    rules=KCMRules(config['L'],config['model'],config['c'],'cpu')
    bare=rules.rates(torch.from_numpy(states)).numpy()
    neighbors=np.arange(N)[:,None]^np.r_[0,1<<np.arange(config['L']-1)][None,:]
    rates=bare[:,:,None]*np.exp(lh[neighbors]-lh[:,None,:]-anchors[None,None,:])
    escape=rates.sum(axis=1)
    assert np.isfinite(rates).all() and np.all(escape>0)
    return ck,net,states,lh,bare,rates,escape

def validate_likelihood(net,config,anchors,lh,bare,escape,device):
    # Compare cached likelihood with the original differentiable path scorer.
    class Field(torch.nn.Module):
        def forward(self,n,a_idx):return net(n.double(),a_idx)
    field=Field();rules=KCMRules(config['L'],config['model'],config['c'],device)
    differences=[]
    with torch.no_grad():
        for a in [0,9,12]:
            cached_sampler=LazyFieldCache(net,a)
            path=simulate(cached_sampler,rules,torch.tensor(a,device=device),float(anchors[a]),
                          config['t'],4,device)
            assert torch.allclose(path['taus'].sum(0),torch.full_like(path['taus'].sum(0),config['t']),atol=2e-4,rtol=0)
            # Score the same recorded paths in double precision on both sides.
            # The author's simulator records float32 states and holding times.
            path={key:value.double() if value.is_floating_point() else value
                  for key,value in path.items()}
            st=path['states'].cpu().numpy()
            ids=(st[:,:,1:]*(1<<np.arange(config['L']-1))).sum(-1).astype(int)
            dt=path['taus'].cpu().numpy()
            jumps=path['jumps'].cpu().numpy()
            k=path['K'].cpu().numpy()
            lp=-(bare[ids].sum(-1)*dt).sum(0)
            for step,b in zip(*np.where(jumps>=0)):
                lp[b]+=np.log(bare[ids[step,b],jumps[step,b]])
            end=(path['xT'].cpu().numpy()[:,1:]*(1<<np.arange(config['L']-1))).sum(-1).astype(int)
            for j in [0,8,12]:
                cached=lp+lh[end,j]-lh[0,j]-anchors[j]*k+(
                    (bare[ids].sum(-1)-escape[ids,j])*dt).sum(0)
                direct=path_logq(field,rules,path,j,float(anchors[j])).cpu().numpy()
                differences.append(float(np.max(np.abs(cached-direct))))
    assert max(differences)<1e-8, differences
    return max(differences)

def make_pool(anchors,lh,bare,rates,escape,n_per,t,seed):
    rng=np.random.default_rng(seed)
    ks=[];lps=[];gs=[];origins=[]
    for j in range(len(anchors)):
        state=np.zeros(n_per,dtype=int)
        clock=np.zeros(n_per);k=np.zeros(n_per)
        lp=np.zeros(n_per);integ=np.zeros((n_per,len(anchors)))
        alive=np.ones(n_per,dtype=bool);steps=0
        while np.any(alive):
            steps+=1
            if steps>10000:raise RuntimeError('Incomplete trajectories')
            rows=np.where(alive)[0];x=state[rows]
            tau=-np.log(rng.random(len(rows)))/escape[x,j]
            dt=np.minimum(tau,t-clock[rows])
            esc=bare[x].sum(-1)
            integ[rows]+=(escape[x]-esc[:,None])*dt[:,None]
            lp[rows]-=esc*dt
            jumps=tau<t-clock[rows]
            jump_rows=rows[jumps];jump_x=x[jumps]
            cumulative=np.cumsum(rates[jump_x,:,j],axis=1)
            u=rng.random(len(jump_rows))*escape[jump_x,j]
            flip=(u[:,None]>=cumulative).sum(1)
            assert np.all(flip>0) and np.all(flip<16)
            lp[jump_rows]+=np.log(bare[jump_x,flip])
            state[jump_rows]^=1<<(flip-1);k[jump_rows]+=1
            clock[rows]+=dt;alive[rows[~jumps]]=False
        g=lp[:,None]+lh[state]-lh[0]-k[:,None]*anchors[None,:]-integ
        ks.append(k);lps.append(lp);gs.append(g);origins.append(np.full(n_per,j))
        print(f'cached anchor {j+1}/{len(anchors)}',flush=True)
    return dict(K=np.concatenate(ks),lp0=np.concatenate(lps),
                G=np.concatenate(gs),origin=np.concatenate(origins),anchors=anchors)

def load_kernel(path):
    global LIB
    LIB=ctypes.CDLL(str(Path(path).resolve()))
    dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    ip=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    ll=ctypes.c_int64;dd=ctypes.c_double
    LIB.dwell_counts.argtypes=[dp,dp,dp,ip,ip,dp,ll,ll,ll,ll,dd,dd,ip]
    LIB.dwell_counts.restype=None

def estimate(pool_map,s,rng,adaptive):
    if adaptive:
        initial=int(rng.integers(M))
        logu=np.log(rng.random(M))
        props=rng.integers(0,M,size=M,dtype=np.int64)
        counts=np.zeros(J,dtype=np.int64)
        LIB.dwell_counts(K,LP0,LQU,pool_map,props,logu,initial,M,PER,J,-float(s),1.,counts)
        assert counts.sum()==M
        selected=np.concatenate([pool_map[j*PER+rng.choice(PER,size=int(c),replace=c>PER)]
                                 for j,c in enumerate(counts) if c])
        alpha=counts/M
    else:
        selected=pool_map;alpha=np.full(J,1/J)
    lw=LP0[selected]-s*K[selected]-logsumexp(G[selected]+np.log(np.clip(alpha,1e-300,None)),axis=1)
    lz=logsumexp(lw)
    theta=(lz-np.log(len(lw)))/20.
    ess=np.exp(2*lz-logsumexp(2*lw))/len(lw)
    assert 0<ess<1.00000001 and np.isfinite(theta)
    return theta,ess

def replicate(rep):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep+1]))
    if rep<0:pool_map=np.arange(M,dtype=np.int64)
    else:pool_map=(rng.integers(0,PER,size=(J,PER))+np.arange(J)[:,None]*PER).reshape(-1)
    values=np.empty((len(SG),2,2))
    for i,s in enumerate(SG):
        for method in range(2):values[i,method]=estimate(pool_map,s,rng,method==0)
    return rep,values

def main():
    global K,LP0,G,ORIGIN,LQU,SG,PER,J,M,SEED
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--n-per',type=int,default=2400)
    ap.add_argument('--n-boot',type=int,default=0)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--seed',type=int,default=20261011)
    args=ap.parse_args();torch.set_num_threads(1)
    SEED=args.seed
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    poolfile=out/'trajectory_pool.npz'
    if not poolfile.exists():
        ck,net,states,lh,bare,rates,escape=learned_tables(args.checkpoint,args.device)
        error=validate_likelihood(net,ck['args'],ck['anchors'],lh,bare,escape,args.device)
        torch.cuda.empty_cache()
        print(f'path likelihood validation maximum error {error:.3e}',flush=True)
        pool=make_pool(np.array(ck['anchors']),lh,bare,rates,escape,args.n_per,20.,SEED)
        np.savez_compressed(poolfile,**pool)
        (out/'likelihood_validation.json').write_text(json.dumps({'max_logq_error':error}))
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    pool=np.load(poolfile)
    K=np.ascontiguousarray(pool['K'],dtype=np.float64)
    LP0=np.ascontiguousarray(pool['lp0'],dtype=np.float64)
    G=np.ascontiguousarray(pool['G'],dtype=np.float64)
    ORIGIN=pool['origin'];J=G.shape[1];M=len(K);PER=M//J
    np.testing.assert_array_equal(ORIGIN,np.repeat(np.arange(J),PER))
    LQU=logsumexp(G-np.log(J),axis=1)
    SG=np.linspace(-1.,1.5,41)
    load_kernel((_PortablePath(__file__).resolve().parents[5] / "experiments")/'flash_van_field2/field_ess_kernels.so')
    # Cross-check accelerated MH against the author's exact evaluation code.
    from kcm_large import scgf_adaptive_pool
    th,es=scgf_adaptive_pool(dict(K=K,lp0=LP0,G=G,origin=ORIGIN),SG[[0,16,40]],20.,seed=202)
    rng=np.random.default_rng(202)
    direct=np.array([estimate(np.arange(M,dtype=np.int64),s,rng,True) for s in SG[[0,16,40]]])
    np.testing.assert_allclose(direct[:,0],th,atol=1e-12)
    np.testing.assert_allclose(direct[:,1],es/M,atol=1e-12)
    _,main=replicate(-1)
    exact=np.loadtxt(SOURCE/'results_neural_L16/scgf_neural_FA_L16_c0.5_t20.0.txt')[:,1]
    scale=max(abs(exact));errors=abs(main[:,:,0]-exact[:,None])/scale
    np.savetxt(out/'main_results.txt',np.column_stack((SG,exact,main[:,0,0],main[:,1,0],errors,
               main[:,0,1],main[:,1,1])),header='s theta_exact theta_mh theta_uniform error_mh error_uniform ess_mh ess_uniform',fmt='%.14e')
    summary={'checkpoint':str(Path(args.checkpoint).resolve()),'seed':SEED,'n_per':PER,'pool_size':M,
             'mh_steps':M,'error_definition':'absolute theta error divided by max abs exact theta on the grid',
             'error_median':np.median(errors,axis=0).tolist(),'error_max':errors.max(axis=0).tolist(),
             'min_ess':main[:,:,1].min(axis=0).tolist(),'mean_ess':main[:,:,1].mean(axis=0).tolist(),
             'training_reads_exact_doob':False,'architecture':ck['args']['architecture'],'evaluation_lookup_only':True,
             'source_checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
    if args.n_boot:
        reps=np.empty((args.n_boot,len(SG),2,2))
        with mp.get_context('fork').Pool(args.workers) as processes:
            for rep,values in processes.imap_unordered(replicate,range(args.n_boot)):
                reps[rep]=values
                if (rep+1)%20==0:print(f'bootstrap replicate {rep+1}',flush=True)
        error_reps=abs(reps[:,:,:,0]-exact[None,:,None])/scale
        np.savez_compressed(out/'full_bootstrap.npz',s=SG,main=main,replicates=reps,
            theta_ci=np.quantile(reps[:,:,:,0],[.025,.975],axis=0),
            error_ci=np.quantile(error_reps,[.025,.975],axis=0),
            ess_ci=np.quantile(reps[:,:,:,1],[.025,.975],axis=0),exact=exact,scale=scale)
        (out/'bootstrap_protocol.json').write_text(json.dumps({
            'n_boot':args.n_boot,'trained_network_fixed':True,'seed':SEED,
            'shared_pool_across_targets':True,'resample':'within each anchor',
            'adaptive_steps':['rerun MH at main budget','reallocate samples by dwell counts',
                              'evaluate adaptive mixture denominator'],
            'ci':'95% percentile','uniform_uses_entire_balanced_pool':True,
            'same_samples_per_target':M,'trajectory_time':20.,'L':16,
            'boundary':'open with site zero pinned up'},indent=2))
    print('EVALUATION_COMPLETE',flush=True)

if __name__=='__main__':main()
