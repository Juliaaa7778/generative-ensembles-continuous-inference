"""Float64 MM on fixed, equal-source pilot; no GPU imports or side effects."""
import numpy as np
from scipy.special import logsumexp

def ratios(logq):
    qu=logsumexp(logq,axis=-1)-np.log(logq.shape[-1])
    return np.exp(logq-qu[...,None]),qu

def allocation(a,n):
    assert np.isfinite(a).all() and min(a)>=0 and abs(a.sum()-1)<1e-12
    q=a*n;c=np.floor(q).astype(np.int64)
    c[np.argsort(-(q-c),kind='stable')[:n-int(c.sum())]]+=1
    assert c.sum()==n and min(c)>=0
    return c

def share(logw):
    x=logsumexp(logw,axis=1);a=np.exp(x-logsumexp(x));return a/a.sum()

def optimize(r,logw,a0,maxiter=100,tol=1e-8):
    r=np.ascontiguousarray(r.reshape(-1,len(a0)))
    logw=logw.ravel();lt=2*(logw-logw.max())
    a=np.maximum(a0,1e-250);a/=a.sum()
    def objective(a):
        d=np.maximum(r@a,1e-300)
        return float(logsumexp(lt-np.log(d))),d
    obj,d=objective(a);history=[obj];residual=np.inf
    for it in range(maxiter):
        lf=lt-2*np.log(d);factor=np.exp(lf-lf.max());g=r.T@factor
        # Common factor in g cancels on normalization; numerically positive floor.
        anew=a*np.sqrt(np.maximum(g,1e-300));anew=np.maximum(anew,1e-250);anew/=anew.sum()
        newobj,newd=objective(anew)
        assert newobj <= obj+2e-10, (it,obj,newobj)
        residual=float(abs(anew-a).sum());a=anew;obj=newobj;d=newd;history.append(obj)
        if residual<tol:break
    lf=lt-2*np.log(d);peak=lf.max();g=r.T@np.exp(lf-peak)
    # Convex first-order gap / objective; zero means certified empirical optimum.
    gap=float(max(0.,np.exp(np.log(max(g.max(),1e-300))+peak-obj)-1))
    return a,dict(iterations=it+1,converged=residual<tol,l1_residual=residual,
                  relative_dual_gap=gap,objective_ratio=float(np.exp(history[-1]-history[0])),
                  max_log_objective_increase=float(max(np.diff(history))),log_objective_history=history)

def evaluate(r,logw,alphas):
    """Independent q_k strata: mu_s=sum_k a_k mean_k[(p/q_a)^s]."""
    K,H=r.shape[:2];aa=np.asarray(alphas);out=[]
    d=(r.reshape(-1,K)@aa.T).reshape(K,H,len(aa))
    for i,a in enumerate(aa):
        active=a>0; lw=logw[active]-np.log(np.maximum(d[active,:,i],1e-300))
        lm1=logsumexp(lw,axis=1)-np.log(H);lm2=logsumexp(2*lw,axis=1)-np.log(H)
        l1=logsumexp(np.log(a[active])+lm1);l2=logsumexp(np.log(a[active])+lm2)
        ess=float(np.exp(2*l1-l2));assert np.isfinite(ess) and 0<ess<=1+1e-9
        out.append(ess)
    return np.array(out)
