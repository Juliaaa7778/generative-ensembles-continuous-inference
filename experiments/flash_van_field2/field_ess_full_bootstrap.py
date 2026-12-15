"""Joint, stratified cached-pool bootstrap of the original ESS estimators.

The trained network is fixed. Each replicate resamples each anchor block, then
reruns MH and reallocates evaluation samples by dwell counts at every target.
All targets share one resampled pool per replicate. Original evaluation budgets
and each experiment's uniform baseline sampling design are retained.
"""
import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

S2=S1=LQ=LQU=BETAS=FIELDS=LIB=None
K=M=STEPS=0
MODE=''
BASE_SEED=20261011

def load_pool(path):
    global S2,S1,LQ,LQU,K,M
    d=np.load(path)
    if d['S2'].ndim==2:
        K,M=d['S2'].shape
    else:
        K=int(d['n_anchor']); M=len(d['S2'])//K
        np.testing.assert_array_equal(d['k_of'],np.repeat(np.arange(K),M))
    S2=np.ascontiguousarray(d['S2'].reshape(-1),dtype=np.float64)
    S1=np.ascontiguousarray(d['S1'].reshape(-1),dtype=np.float64)
    LQ=np.ascontiguousarray(d['logq'].reshape(-1,K),dtype=np.float64)
    LQU=logsumexp(LQ-np.log(K),axis=1)

def load_library(path):
    global LIB
    LIB=ctypes.CDLL(str(Path(path).resolve()))
    dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    ip=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    ll=ctypes.c_int64; dd=ctypes.c_double
    LIB.dwell_counts.argtypes=[dp,dp,dp,ip,ip,dp,ll,ll,ll,ll,dd,dd,ip]
    LIB.dwell_counts.restype=None
    LIB.selected_ess.argtypes=[dp,dp,dp,ip,dp,ll,ll,dd,dd]
    LIB.selected_ess.restype=dd

def one_target(pool_map,beta,field,rng,adaptive):
    n=K*M
    if adaptive:
        # Preserve the original scripts' ordering of random draws.
        if MODE=='3d':
            initial=int(rng.integers(n))
        props=rng.integers(0,n,size=STEPS,dtype=np.int64)
        logu=np.log(rng.random(STEPS))
        if MODE=='2d':
            initial=int(rng.integers(n))
        counts=np.zeros(K,dtype=np.int64)
        LIB.dwell_counts(S2,S1,LQU,pool_map,props,logu,initial,STEPS,M,K,
                         beta,field,counts)
        assert counts.sum()==STEPS
        pieces=[]
        for k,c in enumerate(counts):
            if c:
                pos=k*M+rng.choice(M,size=int(c),replace=c>M)
                pieces.append(pool_map[pos])
        selected=np.ascontiguousarray(np.concatenate(pieces),dtype=np.int64)
        alpha=counts/STEPS
    else:
        alpha=np.full(K,1/K)
        if MODE=='3d':
            # The original 3D baseline evaluates the entire balanced pool.
            selected=pool_map
        else:
            per=STEPS//K
            selected=np.concatenate([pool_map[k*M+rng.choice(M,size=per,
                replace=per>M)] for k in range(K)])
    logalpha=np.log(np.clip(alpha,1e-300,None))
    result=LIB.selected_ess(S2,S1,LQ,selected,logalpha,len(selected),K,beta,field)
    assert np.isfinite(result) and 0<result<=1.00000001
    return result

def replicate(rep):
    t=time.monotonic()
    rng=np.random.default_rng(np.random.SeedSequence([BASE_SEED,2 if MODE=='2d' else 3,rep+1]))
    if rep<0:
        pool_map=np.arange(K*M,dtype=np.int64)
    else:
        pool_map=(rng.integers(0,M,size=(K,M),dtype=np.int64)+
                  np.arange(K,dtype=np.int64)[:,None]*M).reshape(-1)
    out=np.empty((len(BETAS),len(FIELDS),2))
    for bi,beta in enumerate(BETAS):
        for fi,field in enumerate(FIELDS):
            out[bi,fi,0]=one_target(pool_map,float(beta),float(field),rng,True)
            out[bi,fi,1]=one_target(pool_map,float(beta),float(field),rng,False)
    return rep,out,time.monotonic()-t

def validation():
    # Validate both accelerated kernels against direct NumPy implementations.
    rng=np.random.default_rng(814)
    pool_map=(rng.integers(0,M,size=(K,M),dtype=np.int64)+
              np.arange(K,dtype=np.int64)[:,None]*M).reshape(-1)
    beta=float(BETAS[len(BETAS)//2]); field=float(FIELDS[-1])
    nsteps=11003
    props=rng.integers(0,K*M,size=nsteps,dtype=np.int64)
    logu=np.log(rng.random(nsteps)); initial=int(rng.integers(K*M))
    counts=np.zeros(K,dtype=np.int64)
    LIB.dwell_counts(S2,S1,LQU,pool_map,props,logu,initial,nsteps,M,K,beta,field,counts)
    expected=np.zeros(K,dtype=np.int64); cur=initial
    for p,u in zip(props,logu):
        x,y=pool_map[p],pool_map[cur]
        delta=beta*(S2[x]-S2[y])+field*(S1[x]-S1[y])-LQU[x]+LQU[y]
        if delta>=0 or u<delta: cur=p
        expected[cur//M]+=1
    np.testing.assert_array_equal(counts,expected)
    selected=pool_map[rng.integers(0,K*M,size=17019)]
    alpha=counts/nsteps; la=np.log(np.clip(alpha,1e-300,None))
    actual=LIB.selected_ess(S2,S1,LQ,selected,la,len(selected),K,beta,field)
    lw=beta*S2[selected]+field*S1[selected]-logsumexp(LQ[selected]+la,axis=1)
    w=np.exp(lw-lw.max()); reference=w.sum()**2/(np.dot(w,w)*len(w))
    np.testing.assert_allclose(actual,reference,rtol=2e-12,atol=2e-14)
    print(json.dumps({'validation':'passed','dwell_counts_exact':True,
                      'ess_kernel_absolute_error':abs(actual-reference)}),flush=True)

def main():
    global MODE,STEPS,BETAS,FIELDS,BASE_SEED
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['2d','3d'],required=True)
    p.add_argument('--pool',required=True);p.add_argument('--grid',required=True)
    p.add_argument('--library',required=True);p.add_argument('--out',required=True)
    p.add_argument('--n-boot',type=int,default=200)
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--seed',type=int,default=20261011)
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args(); MODE=a.mode; BASE_SEED=a.seed
    load_pool(a.pool);load_library(a.library)
    if MODE=='2d':
        table=np.genfromtxt(a.grid,names=True)
        BETAS=np.unique(table['K']);FIELDS=np.unique(table['B']);STEPS=40000
    else:
        d=json.loads(Path(a.grid).read_text())
        BETAS=np.array(d['betas']);FIELDS=np.array(d['fields']);STEPS=d['n_mcmc']
    validation()
    if a.validate_only: return
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    meta={'mode':MODE,'seed':BASE_SEED,'n_boot':a.n_boot,'n_anchor':K,
          'samples_per_anchor':M,'adaptive_n_used':STEPS,
          'uniform_n_used':K*M if MODE=='3d' else K*(STEPS//K),
          'trained_network_fixed':True,'pool_resampling':'with replacement within each anchor',
          'shared_bootstrap_pool_across_all_targets':True,
          'adaptive_steps':['estimate MH dwell counts','reallocate samples by dwell counts',
                            'evaluate weights with adaptive mixture denominator'],
          'bootstrap_mh_steps_equal_main':True,'ci':'95% percentile',
          'mean_definition':'unweighted average over original 21 B targets',
          'pool_path':str(Path(a.pool).resolve()),
          'pool_sha256':hashlib.sha256(Path(a.pool).read_bytes()).hexdigest()}
    (dest/'protocol.json').write_text(json.dumps(meta,indent=2))
    pending=[i for i in [-1]+list(range(a.n_boot)) if not (dest/f'rep_{i:04d}.npz').exists()]
    print(f'{MODE}: {len(pending)} replicates including main, workers={a.workers}',flush=True)
    with mp.get_context('fork').Pool(a.workers) as pool:
        for rep,result,seconds in pool.imap_unordered(replicate,pending,chunksize=1):
            np.savez_compressed(dest/f'rep_{rep:04d}.npz',ess=result,seconds=seconds)
            done=len(list(dest.glob('rep_*.npz')))
            print(f'{MODE} done {done}/{a.n_boot+1}, rep={rep}, seconds={seconds:.1f}',flush=True)
    point=np.load(dest/'rep_-001.npz')['ess']
    reps=np.stack([np.load(dest/f'rep_{i:04d}.npz')['ess'] for i in range(a.n_boot)])
    averaged=reps.mean(axis=2)
    lo,hi=np.quantile(averaged,[.025,.975],axis=0)
    np.savez_compressed(dest/'ess_full_bootstrap.npz',betas=BETAS,fields=FIELDS,
        main_ess=point,ess_boot=reps,mean=point.mean(axis=1),low=lo,high=hi)
    print(json.dumps({'complete':True,'mode':MODE,'mean_ess':point.mean(axis=(0,1)).tolist(),
                      'median_CI_width':np.median(hi-lo,axis=0).tolist()}),flush=True)

if __name__=='__main__':main()
