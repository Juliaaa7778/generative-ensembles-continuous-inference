"""
Heat bath vs Metropolis for the 2D XY model.

The conditional distribution of one angle given its neighbours is exactly a
von Mises: with local field (hx,hy) = sum_j (cos t_j, sin t_j), h = |field| and
phi = atan2(hy,hx),
    P(t_i | neighbours) ~ exp(beta*J*h*cos(t_i - phi)) = VM(phi, beta*J*h).
So a heat-bath sweep is exact conditional sampling -- no accept/reject, the new
angle is independent of the old one given the neighbourhood.
"""
import math, time
import numpy as np
import torch
from xy_mcmc import _masks, _overrelax, energy
from von_mises import sample_von_mises

def hb_sweep(a, beta, masks, J=1.0):
    for mask in masks:
        hx = (torch.cos(a.roll(-1,2))+torch.cos(a.roll(1,2))
              +torch.cos(a.roll(-1,1))+torch.cos(a.roll(1,1)))
        hy = (torch.sin(a.roll(-1,2))+torch.sin(a.roll(1,2))
              +torch.sin(a.roll(-1,1))+torch.sin(a.roll(1,1)))
        h = torch.sqrt(hx*hx+hy*hy)
        phi = torch.atan2(hy,hx)
        new = sample_von_mises(phi, (beta*J)*h)
        a = torch.where(mask, new, a)
    return (a+math.pi)%(2*math.pi)-math.pi

def mh_sweep(a, beta, step, masks, J=1.0):
    for mask in masks:
        prop = a + (torch.rand_like(a)*2-1)*step
        nb=(a.roll(-1,2),a.roll(1,2),a.roll(-1,1),a.roll(1,1))
        eo=-J*sum(torch.cos(a-n) for n in nb); en=-J*sum(torch.cos(prop-n) for n in nb)
        ac=(torch.rand_like(a).log() < -beta*(en-eo))&mask
        a=torch.where(ac,prop,a)
    return (a+math.pi)%(2*math.pi)-math.pi

def run(beta, mode, overrelax, L=16, chains=4096, therm=400, meas=1200,
        device='cuda:5', seed=3, n_blocks=40):
    torch.manual_seed(seed)
    dev=torch.device(device)
    a=(torch.rand(chains,L,L,device=dev,dtype=torch.float64)*2-1)*math.pi
    a[:,0,0]=0.0
    m0,m1=_masks(L,dev)
    keep=torch.ones(L,L,device=dev,dtype=torch.bool); keep[0,0]=False
    masks=(m0&keep, m1&keep)
    step=float(np.clip(2.4/math.sqrt(max(beta,1e-3)),0.25,2*math.pi))
    def one():
        nonlocal a
        a = hb_sweep(a,beta,masks) if mode=='hb' else mh_sweep(a,beta,step,masks)
        for _ in range(overrelax):
            a=_overrelax(a,masks)
    for _ in range(therm): one()
    torch.cuda.synchronize(dev); t0=time.time()
    sE=0.0; sE2=0.0; n=0
    blocks=[]; bs=max(meas//n_blocks,1); cur=0.0; cn=0
    for _ in range(meas):
        one()
        E=energy(a)
        sE+=E.sum().item(); sE2+=(E**2).sum().item(); n+=chains
        cur+=E.mean().item(); cn+=1
        if cn==bs: blocks.append(cur/cn); cur=0.0; cn=0
    torch.cuda.synchronize(dev); dt=time.time()-t0
    Em=sE/n; var=sE2/n-Em**2; sig=math.sqrt(max(var,0))
    bl=np.array(blocks); err=bl.std(ddof=1)/math.sqrt(len(bl))
    neff=(sig/err)**2
    return dict(E=Em/L**2, sig=sig, err=err, neff=neff, t=dt, rate=neff/dt)

print(f"{'beta':>6} {'method':>14} {'E/N':>11} {'err_E':>10} {'n_eff':>10} {'sec':>7} {'n_eff/s':>10}")
for beta in [0.4, 0.9, 1.375, 2.0]:
    for mode,ov,label in [('mh',1,'MH+ov1'),('hb',0,'HB'),('hb',1,'HB+ov1'),('hb',3,'HB+ov3')]:
        r=run(beta,mode,ov)
        print(f"{beta:6.3f} {label:>14} {r['E']:+11.6f} {r['err']:10.3e} "
              f"{r['neff']:10.3e} {r['t']:7.1f} {r['rate']:10.3e}", flush=True)
