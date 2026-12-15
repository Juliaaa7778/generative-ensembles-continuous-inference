"""
Large-L machinery for the KCM SCGF demo (CPU, sparse).

Two changes are needed to go beyond L~10:

1. EXACT REFERENCE.  `KCM1D.scgf_finite_time` forms the dense 2^{L-1} x 2^{L-1}
   matrix exponential, which dies at L=14.  The estimator's target only needs a
   single vector, so use expm_multiply on a sparse generator:
       theta_t(s) = (1/t) log [ 1^T exp(t W_s) e_{x0} ].

2. ANCHOR PROPOSALS.  The Doob transform built from the leading eigenvector of
   W_s degrades badly for s > 0 at large L: ARPACK returns a MIXED-SIGN vector
   whose entries span ~1e18, so the induced "rates" can be negative.  Measured
   at L=12/14/16, s=+1.5 -> mixed sign every time.

   Fix: use the FINITE-TIME backward vector
       h(x) = [ exp(t W_s^T) 1 ](x),
   which is strictly positive by construction (a positive matrix applied to the
   all-ones vector) and is in fact the *correct* optimal proposal for a
   finite-t estimator --- the eigenvector is only its t -> infinity limit.

   The induced (time-homogeneous approximation of the) Doob process is
       w^D_{x->y} = h(y) e^{-s} w_{x->y} / h(x),     R^D(x) = sum_y w^D_{x->y}.
   Unlike the eigenvector case there is no closed form R^D = escape + theta, so
   R^D is tabulated explicitly.  Reweighting stays analytic because we record
   each path's own log-density under every proposal.

Trajectory bookkeeping
----------------------
For a general (non-eigen) proposal the jump-chain term no longer cancels, so we
record, per trajectory:
    K   : activity (number of jumps)
    A   : time-integrated BARE escape rate
    lp0 : log-density of the path under the BARE dynamics (jumps + survival)
    G[:, j] : log-density under proposal j
The target integrand is  lp0 - s*K,  and the estimator is
    theta(s) = (1/t) [ logsumexp( lp0 - sK - log sum_j alpha_j exp(G[:,j]) ) - log M ].
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.special import logsumexp


def sparse_tilted_generator(kcm, s):
    n = kcm.n
    es = np.exp(-s)
    rows, cols, vals = [], [], []
    for x in range(n):
        for (y, r) in kcm.trans[x]:
            rows.append(y); cols.append(x); vals.append(es * r)
        rows.append(x); cols.append(x); vals.append(-kcm.escape[x])
    return sp.csc_matrix((vals, (rows, cols)), shape=(n, n))


def exact_scgf_finite_time(kcm, s, t, W=None):
    """theta_t(s) = (1/t) log [1^T exp(t W_s) e_{x0}] via sparse expm_multiply."""
    if W is None:
        W = sparse_tilted_generator(kcm, s)
    v = np.zeros(kcm.n); v[kcm.init_pos] = 1.0
    return float(np.log(expm_multiply(t * W, v).sum()) / t)


def exact_scgf_curve(kcm, s_grid, t, verbose=False):
    out = np.empty(len(s_grid))
    for i, s in enumerate(s_grid):
        out[i] = exact_scgf_finite_time(kcm, s, t)
        if verbose and (i % 10 == 0):
            print(f"    exact {i+1}/{len(s_grid)}", flush=True)
    return out


def exact_chi(kcm, s_grid, t, h=2e-3):
    """chi(s) = theta''(s) by central differences on the finite-time SCGF."""
    chi = np.empty(len(s_grid))
    for i, s in enumerate(s_grid):
        tp = exact_scgf_finite_time(kcm, s + h, t)
        t0 = exact_scgf_finite_time(kcm, s, t)
        tm = exact_scgf_finite_time(kcm, s - h, t)
        chi[i] = (tp - 2 * t0 + tm) / (h * h)
    return chi


# ----------------------------------------------------------------------
#  Finite-time Doob proposal
# ----------------------------------------------------------------------
class FiniteTimeDoob:
    """Strictly positive tilted proposal built from h = exp(t W_s^T) 1."""

    def __init__(self, kcm, s, t):
        W = sparse_tilted_generator(kcm, s)
        h = expm_multiply(t * W.T.tocsc(), np.ones(kcm.n))
        if not np.all(h > 0):
            raise RuntimeError(f"non-positive backward vector at s={s}")
        self.logh = np.log(h)
        self.s = float(s)
        es = np.exp(-s)
        self.targets, self.rates, self.lograte = [], [], []
        R = np.zeros(kcm.n)
        for x in range(kcm.n):
            tg = np.array([y for (y, _) in kcm.trans[x]], dtype=np.int64)
            if len(tg) == 0:
                self.targets.append(tg); self.rates.append(np.array([]))
                self.lograte.append(np.array([])); continue
            base = np.array([r for (_, r) in kcm.trans[x]])
            rt = np.exp(self.logh[tg] - self.logh[x]) * es * base
            self.targets.append(tg); self.rates.append(rt)
            self.lograte.append(np.log(rt))
            R[x] = rt.sum()
        self.R = R

    def sample(self, kcm, t, rng):
        """One path; returns (K, A, lp0, logq) where lp0 is the BARE log-density."""
        x = kcm.init_pos
        tc = 0.0; K = 0; A = 0.0; lp0 = 0.0; lq = 0.0
        while True:
            r = self.R[x]
            if r <= 0:
                dt = t - tc
                A += kcm.escape[x] * dt
                lp0 += -kcm.escape[x] * dt
                break
            tau = rng.exponential(1.0 / r)
            if tc + tau >= t:
                dt = t - tc
                A += kcm.escape[x] * dt
                lp0 += -kcm.escape[x] * dt
                lq += -r * dt
                break
            A += kcm.escape[x] * tau
            lp0 += -kcm.escape[x] * tau
            lq += -r * tau
            rt = self.rates[x]
            cw = np.cumsum(rt)
            j = int(np.searchsorted(cw, rng.random() * cw[-1]))
            lp0 += np.log(kcm.trans[x][j][1])
            lq += self.lograte[x][j]
            x = int(self.targets[x][j]); K += 1; tc += tau
        return K, A, lp0, lq

    def score(self, kcm, path):
        """Re-score a recorded path under THIS proposal."""
        lq = 0.0
        for (x, tau, j) in path:
            lq += -self.R[x] * tau
            if j >= 0:
                lq += self.lograte[x][j]
        return lq

    def sample_path(self, kcm, t, rng):
        """Sample and RECORD the path so it can be re-scored under any proposal."""
        x = kcm.init_pos
        tc = 0.0; K = 0; A = 0.0; lp0 = 0.0; path = []
        while True:
            r = self.R[x]
            if r <= 0:
                dt = t - tc
                path.append((x, dt, -1))
                A += kcm.escape[x] * dt; lp0 += -kcm.escape[x] * dt
                break
            tau = rng.exponential(1.0 / r)
            if tc + tau >= t:
                dt = t - tc
                path.append((x, dt, -1))
                A += kcm.escape[x] * dt; lp0 += -kcm.escape[x] * dt
                break
            path.append((x, tau, j := int(np.searchsorted(
                np.cumsum(self.rates[x]), rng.random() * self.rates[x].sum()))))
            A += kcm.escape[x] * tau
            lp0 += -kcm.escape[x] * tau + np.log(kcm.trans[x][j][1])
            x = int(self.targets[x][j]); K += 1; tc += tau
        return path, K, A, lp0


def build_ft_doob_pool(kcm, t, n_per, s_anchors, seed=0, verbose=False):
    """Multi-anchor pool with finite-time Doob proposals; cross-scored."""
    s_anchors = np.asarray(s_anchors, float)
    J = len(s_anchors)
    props = []
    for j, sj in enumerate(s_anchors):
        props.append(FiniteTimeDoob(kcm, sj, t))
        if verbose:
            print(f"    proposal {j+1}/{J} (s={sj:.3f}) built", flush=True)

    paths, orig = [], []
    Ks, As, LP0 = [], [], []
    for j in range(J):
        rng = np.random.default_rng(seed + 1000 * j)
        for _ in range(n_per):
            p, K, A, lp0 = props[j].sample_path(kcm, t, rng)
            paths.append(p); orig.append(j)
            Ks.append(K); As.append(A); LP0.append(lp0)
        if verbose:
            print(f"    sampled anchor {j+1}/{J}", flush=True)

    M = len(paths)
    G = np.empty((M, J))
    for j in range(J):
        pj = props[j]
        for i, p in enumerate(paths):
            G[i, j] = pj.score(kcm, p)
        if verbose:
            print(f"    scored under proposal {j+1}/{J}", flush=True)

    return {"K": np.array(Ks, float), "A": np.array(As, float),
            "lp0": np.array(LP0), "G": G, "origin": np.array(orig, np.int64),
            "s_anchors": s_anchors,
            "meta": {"t": t, "n_per": n_per, "L": kcm.L, "model": kcm.model,
                     "sampler": "finite-time-doob"}}


# ----------------------------------------------------------------------
#  Estimators for the general (non-cancelling) pool
# ----------------------------------------------------------------------
def _ess(lw):
    lt = lw - logsumexp(lw)
    return float(np.exp(-logsumexp(2.0 * lt)))


def scgf_from_pool(pool, s_grid, t, log_alpha=None):
    K, lp0, G, origin = pool["K"], pool["lp0"], pool["G"], pool["origin"]
    J = G.shape[1]; M = len(K)
    if log_alpha is None:
        log_alpha = np.log(np.bincount(origin, minlength=J) / M)
    logq = logsumexp(G + log_alpha[None, :], axis=1)
    th, es = np.empty(len(s_grid)), np.empty(len(s_grid))
    for i, s in enumerate(s_grid):
        lw = (lp0 - s * K) - logq
        th[i] = (logsumexp(lw) - np.log(M)) / t
        es[i] = _ess(lw)
    return th, es


def scgf_adaptive_pool(pool, s_grid, t, seed=0):
    """MH alpha + the paper's resampling step."""
    K, lp0, G, origin = pool["K"], pool["lp0"], pool["G"], pool["origin"]
    J = G.shape[1]; M = len(K)
    rng = np.random.default_rng(seed)
    idx_by = [np.where(origin == j)[0] for j in range(J)]
    logq_u = logsumexp(G - np.log(J), axis=1)
    th, es = np.empty(len(s_grid)), np.empty(len(s_grid))
    for i, s in enumerate(s_grid):
        lw0 = (lp0 - s * K) - logq_u
        cur = int(rng.integers(M))
        lr = np.log(rng.random(M)); prop = rng.integers(0, M, size=M)
        rec = np.empty(M, np.int64)
        for q in range(M):
            p = prop[q]
            d = lw0[p] - lw0[cur]
            if d >= 0 or lr[q] < d:
                cur = p
            rec[q] = cur
        N_acc = np.bincount(origin[rec], minlength=J)
        alpha = N_acc / N_acc.sum()
        pick = [rng.choice(idx_by[j], size=int(N_acc[j]),
                           replace=int(N_acc[j]) > len(idx_by[j]))
                for j in range(J) if N_acc[j] > 0]
        sel = np.concatenate(pick)
        la = np.log(np.clip(alpha, 1e-300, None))
        lq = logsumexp(G[sel] + la[None, :], axis=1)
        lw = (lp0[sel] - s * K[sel]) - lq
        th[i] = (logsumexp(lw) - np.log(len(sel))) / t
        es[i] = _ess(lw)
    return th, es


def bootstrap_pool(pool, s_grid, t, n_boot=200, seed=0):
    K, lp0, G, origin = pool["K"], pool["lp0"], pool["G"], pool["origin"]
    J = G.shape[1]
    idx_by = [np.where(origin == j)[0] for j in range(J)]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(s_grid)))
    for b in range(n_boot):
        sel = np.concatenate([rng.choice(ix, size=len(ix), replace=True)
                              for ix in idx_by])
        sub = {"K": K[sel], "lp0": lp0[sel], "G": G[sel], "origin": origin[sel]}
        draws[b] = scgf_from_pool(sub, s_grid, t)[0]
    return np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
