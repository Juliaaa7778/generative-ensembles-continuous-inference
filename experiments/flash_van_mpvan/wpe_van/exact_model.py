"""Full-state, float64 neural VFE and coverage diagnostics; evaluation only."""
import json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.special import logsumexp
from .physics import bits_from_ids, WPE, enumerate_delta, exact_thermo
from .model import load_model


@torch.no_grad()
def enumerate_model_logq(model, beta_bins, batch=2048):
    """Ascending binary IDs; complement has index 2**N-1-id.

    Evaluate the base network once per state, then symmetrize exactly. This
    avoids evaluating both members of each Z2 pair twice. Never used to train.
    """
    if model.config.n>24: raise ValueError('exact diagnostic requires N<=24')
    model=model.double().eval()
    count=1<<model.config.n
    result=np.empty((count,beta_bins),dtype=np.float64)
    for k in range(beta_bins):
        start=time.perf_counter()
        for lo in range(0,count,batch):
            hi=min(count,lo+batch)
            bits=torch.tensor(bits_from_ids(np.arange(lo,hi),model.config.n),
                              dtype=torch.long,device=model.device)
            indices=torch.full((hi-lo,),k,dtype=torch.long,device=model.device)
            result[lo:hi,k]=model.base_log_prob(bits,indices).cpu().numpy()
        if model.config.z2:
            result[:,k]=np.logaddexp(result[:,k],result[::-1,k])-np.log(2.)
        if abs(float(logsumexp(result[:,k])))>1e-10:
            raise AssertionError('neural distribution failed float64 normalization')
        print(json.dumps({'exact_anchor':k,'seconds':time.perf_counter()-start}),flush=True)
    return result


def distribution_metrics(logq,delta,e0,n,beta):
    logq=np.asarray(logq,dtype=np.float64)
    logmass=float(logsumexp(logq))
    if abs(logmass)>1e-10: raise ValueError('q is not normalized')
    q=np.exp(logq); exact=exact_thermo(delta,e0,n,beta)
    logp=-beta*delta-logsumexp(-beta*delta)
    p=np.exp(logp)
    # Center around the known exact free energy before summation to avoid
    # subtraction of large almost equal extensive free energies.
    gap=float(q@(delta+(logq+logsumexp(-beta*delta))/beta))
    f=exact['F']+gap
    moments=[]
    for thermal_cutoff in [.1,1.]:
        mask=beta*delta<=thermal_cutoff
        moments.append({'beta_delta_cutoff':thermal_cutoff,'exact_mass':float(p[mask].sum()),
                        'proposal_mass':float(q[mask].sum())})
    return {'beta':float(beta),'normalization_error':float(np.expm1(logmass)),
            'exact_F':exact['F'],'vfe_F':f,'vfe_f':f/n,'vfe_gap':gap,
            'vfe_relerr':gap/abs(exact['F']),
            'undercovered_exact_mass_ratio_lt_0p1':float(p[logq-logp<np.log(.1)].sum()),
            'undercovered_exact_mass_ratio_lt_0p5':float(p[logq-logp<np.log(.5)].sum()),
            'low_energy_mass':moments}


def audit_checkpoint(path,instance_path,out,device='cuda:0',batch=2048):
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    ins=WPE.load(instance_path); model,ckpt=load_model(path,device,ins.digest)
    start=time.perf_counter()
    logq=enumerate_model_logq(model,len(ckpt['betas']),batch)
    np.save(out/'logq.npy',logq)
    delta=enumerate_delta(ins)
    rows=[distribution_metrics(logq[:,k],delta,ins.e0,ins.n,b) for k,b in enumerate(ckpt['betas'])]
    info={'checkpoint':str(Path(path).resolve()),'instance_hash':ins.digest,
          'step':ckpt['step'],'seed':ckpt['model_seed'],'parameters':model.parameter_count,
          'dtype':'float64','states':len(logq),'seconds':time.perf_counter()-start,'anchors':rows,
          'max_anchor_relerr':max(r['vfe_relerr'] for r in rows)}
    (out/'metrics.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info),flush=True)
    return info
