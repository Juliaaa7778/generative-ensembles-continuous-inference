"""Exact conditional MIS variance and mixture coverage; no KL comparisons."""
import numpy as np
from scipy.special import logsumexp
from .exact_model import distribution_metrics


def exact_stratified_variance(logq,logp,alpha,counts):
    """Variance of Z_hat/Z for independent fixed-count component draws.

    Each column of logq and logp is a normalized full-state distribution.
    Conditional on pilot alpha, Var = sum alpha_k²/n_k Var_qk(p/q_alpha).
    This quantifies sampling error independently of realized pool luck.
    """
    logq=np.asarray(logq,float);alpha=np.asarray(alpha,float);counts=np.asarray(counts,int)
    if logq.ndim!=2 or logq.shape[1]!=len(alpha) or counts.shape!=alpha.shape:
        raise ValueError('component shape mismatch')
    if not np.isclose(alpha.sum(),1.) or np.any(alpha<0) or np.any(counts<1):
        raise ValueError('invalid weights or sample counts')
    if np.max(np.abs(logsumexp(logq,axis=0)))>1e-10 or abs(logsumexp(logp))>1e-10:
        raise ValueError('probabilities must be normalized')
    lwa=np.full_like(alpha,-np.inf);np.log(alpha,out=lwa,where=alpha>0)
    lmix=logsumexp(logq+lwa,axis=1);ratio=np.exp(logp-lmix)
    means=[];variances=[]
    for k in range(len(alpha)):
        q=np.exp(logq[:,k]);mean=float(q@ratio)
        means.append(mean);variances.append(float(q@((ratio-mean)**2)))
    return {'relative_Z_variance':float(np.sum(alpha**2/counts*np.array(variances))),
            'relative_Z_expectation':float(alpha@means),
            'component_relative_weight_means':means,
            'undercovered_exact_mass_ratio_lt_0p1':float(np.exp(logp[lmix-logp<np.log(.1)]).sum())}
