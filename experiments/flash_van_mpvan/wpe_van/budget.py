"""Nested ancestral samples and lossless count compression for small-N studies.

Probability tables cache ONLY neural likelihoods, never target probabilities.
Full-state count compression is an N=20 evaluation optimization, not a scalable
replacement for the original sample-pool pipeline.
"""
import numpy as np
import torch
from scipy.special import logsumexp
from .estimation import mixture_log_prob


def bits_to_ids(bits):
    bits=np.asarray(bits)
    if bits.ndim!=2 or bits.shape[1]>24 or not np.all((bits==0)|(bits==1)):
        raise ValueError('expected binary configurations with N<=24')
    return (bits.astype(np.uint32)@np.left_shift(np.uint32(1),np.arange(bits.shape[1],dtype=np.uint32))).astype(np.uint32)


def counts_from_ids(ids,nstates):
    if np.any(np.asarray(ids)<0) or np.any(np.asarray(ids)>=nstates):raise ValueError('invalid state id')
    return np.stack([np.bincount(row.astype(np.int64),minlength=nstates) for row in ids])


@torch.no_grad()
def count_estimate(counts,energy,logq,beta,alpha):
    """Exact same stratified estimator as an expanded pool; GPU or CPU.

    counts is [budgets, components, states], with at least two samples/component.
    No exact partition function is accessed here.
    """
    if counts.ndim!=3 or logq.shape!=(counts.shape[2],counts.shape[1]):raise ValueError('shape mismatch')
    if torch.any(alpha<0) or not torch.isclose(alpha.sum(),alpha.new_tensor(1.)):raise ValueError('invalid alpha')
    n=counts.sum(-1)
    if torch.any(n<2) or torch.any(counts<0):raise ValueError('need >=2 samples/component')
    lqa=torch.logsumexp(logq+alpha.log()[None,:],dim=1)
    shift=energy.min();lw=-beta*(energy-shift)-lqa;scale=lw.max();z=(lw-scale).exp()
    first=counts@z;second=counts@(z*z);means=first/n
    variances=((second-first*means)/(n-1)).clamp_min(0.)
    mean=(means*alpha).sum(-1);var=(variances*alpha.square()/n).sum(-1)
    logz=-beta*shift+scale+mean.log()
    return {'F':-logz/beta,'F_se_conditional':var.sqrt()/mean/beta,'logZ':logz}


def allocate_weights(alpha,total):
    a=np.asarray(alpha,float)
    if total<1 or np.any(a<0) or not np.isclose(a.sum(),1.):raise ValueError('invalid allocation')
    raw=a*total;counts=np.floor(raw).astype(np.int64)
    leftover=total-int(counts.sum())
    order=np.argsort(-(raw-counts),kind='stable');counts[order[:leftover]]+=1
    return counts


def histogram_resample(counts,quota,rng):
    """Same law as uniform pool-index selection in the original estimator.

    Without replacement when quota<=pool count, otherwise with replacement.
    Counts preserve duplicates in the original neural draws.
    """
    counts=np.asarray(counts,dtype=np.int64);n=int(counts.sum())
    if quota<0 or n<1:raise ValueError('invalid resampling quota/pool')
    positive=np.flatnonzero(counts)
    if quota==0:return positive,np.zeros(len(positive),dtype=np.int64)
    c=counts[positive]
    if quota==n:return positive,c.copy()
    if quota<n:return positive,rng.multivariate_hypergeometric(c,int(quota),method='marginals')
    return positive,rng.multinomial(int(quota),c/n)


def count_resampled_estimate(counts,energy,logq,beta,quota,rng):
    alpha=np.asarray(quota,float)/np.sum(quota)
    lqa=mixture_log_prob(logq,alpha);shift=float(np.min(energy))
    lw=-beta*(energy-shift)-lqa;scale=float(lw.max());z=np.exp(lw-scale)
    total=0.
    for k,n in enumerate(quota):
        ids,c=histogram_resample(counts[k],int(n),rng);total+=float(c@z[ids])
    logz=-beta*shift+scale+np.log(total/np.sum(quota))
    return -logz/beta
