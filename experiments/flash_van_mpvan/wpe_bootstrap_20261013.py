"""FA-consistent anchor-pool bootstrap, including MH allocation and denominator."""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse, ctypes, json, hashlib, multiprocessing as mp, time, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0,str((_PortablePath(__file__).resolve().parents[2] / "experiments")/'flash_van_mpvan'))
from wpe_van.physics import exact_thermo, WPE
from wpe_van.estimation import resampled_estimate

E=G=QU=ZERO=BETA=LIB=STATS=None
M=J=PER=NSPIN=0
SEED=2026101331

def load(path,region):
    global E,G,QU,ZERO,BETA,LIB,STATS,M,J,PER,NSPIN
    root=(_PortablePath(__file__).resolve().parents[2] / "experiments")/'flash_van_mpvan'
    d=np.load(path)
    E=np.ascontiguousarray(d['energy'],dtype=np.float64)
    G=np.ascontiguousarray(d['logq'],dtype=np.float64)
    M,J=G.shape;PER=M//J;NSPIN=int(d['n'])
    assert M==360000
    np.testing.assert_array_equal(d['source'],np.repeat(np.arange(J),PER))
    ins=WPE.load(root/'runs/instance0/instance.npz')
    np.testing.assert_allclose(E,ins.energy(d['bits']),rtol=0,atol=1e-14)
    assert str(d['instance_hash'])==ins.digest
    QU=np.ascontiguousarray(logsumexp(G-np.log(J),axis=1))
    ZERO=np.zeros(M,dtype=np.float64)
    info=json.loads((root/'runs/instance0/experiment.json').read_text())
    BETA=np.array(info['regions'][region]['eval_betas'])
    LIB=ctypes.CDLL(str((_PortablePath(__file__).resolve().parents[2] / "experiments")/'flash_van_field2/field_ess_kernels.so'))
    STATS=ctypes.CDLL(str(Path(__file__).with_name('wpe_statistics.so')))
    dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    ip=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    ll,dd=ctypes.c_int64,ctypes.c_double
    LIB.dwell_counts.argtypes=[dp,dp,dp,ip,ip,dp,ll,ll,ll,ll,dd,dd,ip]
    STATS.statistics.argtypes=[dp,dp,ip,dp,ll,ll,dd,ll,dp]
    STATS.statistics.restype=None
    return d

def estimate(pool_map,beta,rng,return_alpha=False):
    initial=int(rng.integers(M))
    logu=np.log(rng.random(M))
    props=rng.integers(0,M,size=M,dtype=np.int64)
    counts=np.zeros(J,dtype=np.int64)
    LIB.dwell_counts(E,ZERO,QU,pool_map,props,logu,initial,M,PER,J,-float(beta),0.,counts)
    assert counts.sum()==M
    selected=np.ascontiguousarray(np.concatenate([
        pool_map[j*PER+rng.choice(PER,size=int(c),replace=c>PER)]
        for j,c in enumerate(counts) if c]),dtype=np.int64)
    assert len(selected)==M
    la=np.full(J,-np.inf);positive=counts>0;la[positive]=np.log(counts[positive]/M)
    result=np.empty(2,dtype=np.float64)
    STATS.statistics(E,G,selected,la,M,J,float(beta),NSPIN,result)
    if return_alpha: return result,counts/M,len(np.unique(selected))
    return result

def validate(d):
    rng=np.random.default_rng(44)
    identity=np.arange(M,dtype=np.int64)
    # Direct Python chain compared with the kernel on a small independent chain.
    steps=3001;props=rng.integers(M,size=steps,dtype=np.int64);u=np.log(rng.random(steps));initial=121
    beta=float(BETA[len(BETA)//2]);counts=np.zeros(J,dtype=np.int64)
    LIB.dwell_counts(E,ZERO,QU,identity,props,u,initial,steps,PER,J,-beta,0.,counts)
    expected=np.zeros(J,dtype=np.int64);cur=initial;lw=-beta*E-QU
    for p,v in zip(props,u):
        if v<min(0.,lw[p]-lw[cur]):cur=p
        expected[cur//PER]+=1
    np.testing.assert_array_equal(counts,expected)
    for b in [BETA[0],beta,BETA[-1]]:
        rng=np.random.default_rng(46)
        selected=rng.integers(M,size=17301,dtype=np.int64)
        a=np.arange(1,J+1,dtype=float);a/=a.sum();la=np.log(a)
        result=np.empty(2,dtype=float)
        STATS.statistics(E,G,selected,la,len(selected),J,float(b),NSPIN,result)
        weights=-b*E[selected]-logsumexp(G[selected]+la,axis=1)
        direct=-float(logsumexp(weights)-np.log(len(selected)))/(b*NSPIN)
        norm=np.exp(weights-logsumexp(weights));ess=1/(norm@norm*len(norm))
        np.testing.assert_allclose(result,[direct,ess],rtol=2e-12,atol=2e-14)
    # Original WPE source-matched estimator must match for identical allocation/RNG.
    counts=np.full(J,M//J,dtype=np.int64);counts[0]+=1000;counts[-1]-=1000
    rng=np.random.default_rng(77)
    selected=np.concatenate([rng.choice(np.arange(j*PER,(j+1)*PER),int(c),replace=c>PER)
                             for j,c in enumerate(counts)])
    result=np.empty(2);la=np.log(counts/M)
    STATS.statistics(E,G,selected,la,M,J,beta,NSPIN,result)
    old=resampled_estimate(d,beta,counts,np.random.default_rng(77))
    np.testing.assert_allclose(result,[old['F']/NSPIN,old['nominal_ess']/M],rtol=2e-12,atol=2e-14)
    print('VALIDATION_PASSED energy, MH, denominator, original source allocation',flush=True)

def replicate(rep):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep+1]))
    pool_map=np.arange(M,dtype=np.int64) if rep<0 else (
        rng.integers(PER,size=(J,PER),dtype=np.int64)+np.arange(J)[:,None]*PER).ravel()
    values=np.empty((len(BETA),2))
    for i,beta in enumerate(BETA):values[i]=estimate(pool_map,beta,rng)
    return rep,values

def main():
    global SEED
    ap=argparse.ArgumentParser();ap.add_argument('--pool',required=True);ap.add_argument('--region',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--n-boot',type=int,default=200)
    ap.add_argument('--workers',type=int,default=16);ap.add_argument('--seed',type=int,default=SEED)
    args=ap.parse_args();SEED=args.seed
    d=load(args.pool,args.region);validate(d)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();rng=np.random.default_rng(np.random.SeedSequence([SEED,0]))
    main_values=[];alphas=[];uniques=[]
    for beta in BETA:
        v,a,u=estimate(np.arange(M,dtype=np.int64),beta,rng,True)
        main_values.append(v);alphas.append(a);uniques.append(u)
    main_values=np.array(main_values)
    ref=np.load((_PortablePath(__file__).resolve().parents[2] / "experiments")/'flash_van_mpvan/runs/instance0/exact.npz')
    assert str(ref['instance_hash'])==str(d['instance_hash'])
    exact=np.array([exact_thermo(ref['delta'],float(ref['e0']),int(ref['n']),b)['F']/NSPIN for b in BETA])
    error=abs(main_values[:,0]-exact)/abs(exact)
    np.savez_compressed(out/'main.npz',beta=BETA,main=main_values,exact=exact,alpha=alphas,unique_entries=uniques)
    print(json.dumps({'main_complete':True,'region':args.region,'max_relerr':float(error.max()),
                      'median_relerr':float(np.median(error)),'elapsed':time.monotonic()-start}),flush=True)
    pending=[r for r in range(args.n_boot) if not (out/f'boot_{r:03d}.npy').exists()]
    if pending:
        with mp.get_context('fork').Pool(args.workers) as workers:
            for done,(rep,v) in enumerate(workers.imap_unordered(replicate,pending)):
                np.save(out/f'boot_{rep:03d}.npy',v)
                if (done+1)%20==0:print(f'bootstrap {done+1}/{len(pending)}, {time.monotonic()-start:.1f}s',flush=True)
    if args.n_boot:
        draws=np.stack([np.load(out/f'boot_{r:03d}.npy') for r in range(args.n_boot)])
        error_draws=abs(draws[:,:,0]-exact)/abs(exact)
        np.savez_compressed(out/'full_bootstrap.npz',beta=BETA,main=main_values,exact=exact,alpha=alphas,
            unique_entries=uniques,replicates=draws,f_ci=np.quantile(draws[:,:,0],[.025,.975],axis=0),
            error=error,error_ci=np.quantile(error_draws,[.025,.975],axis=0))
    protocol={'region':args.region,'n_boot':args.n_boot,'mh_seed':SEED,'pool_seed':int(d['seed']),
              'n_eval_pool':M,'n_reallocated_entries':M,'mh_steps':M,'burnin':0,'n_anchor':J,
              'samples_per_anchor':PER,'models':json.loads(str(d['models'])),
              'pool_sha256':hashlib.sha256(Path(args.pool).read_bytes()).hexdigest(),
              'resampling':'within anchor blocks jointly across targets, rerun MH, reallocate by dwell counts, adaptive denominator',
              'trained_network_fixed':True,'sampling_repetitions':1,'smoothing':False,
              'ci':'pointwise 95% percentile, reference fixed, conditional on frozen trained network',
              'relative_error_ci':'2.5 and 97.5 percentiles of absolute relative deviations from exact reference',
              'median_relerr':float(np.median(error)),'max_relerr':float(error.max()),
              'elapsed_seconds':time.monotonic()-start}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('FULL_PIPELINE_COMPLETE',flush=True)

if __name__=='__main__':main()
