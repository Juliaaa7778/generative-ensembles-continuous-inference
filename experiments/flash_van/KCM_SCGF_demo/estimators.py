"""
SCGF estimators over a Doob-anchor trajectory pool.

Three variants, all sharing the same reduced log-quantities:
    g_target(omega; s*) = -A - s* K
    G[:, j]             = g_ref(omega; s_j)          (from doob_pool)

  * `scgf_deterministic` : mixture weights = actual pool fractions n_j / M.
        This is the balance-heuristic / deterministic-mixture MIS estimator.
  * `scgf_adaptive`      : MH-estimated alpha_j(s*) PLUS the resampling step
        that the paper's free_energy_surface.py performs (build_reweighted_pool).
        Without that resampling the denominator alpha_j disagrees with the pool
        composition n_j/M and the estimator is biased --- an O(1e-2) error floor
        that does NOT shrink with more samples.
  * `scgf_adaptive_noresample` : the buggy variant, kept so the bias can be
        exhibited rather than merely asserted.

All return (theta_hat, ESS).  `bootstrap_scgf` gives percentile CIs by
resampling trajectories within each anchor.
"""

import numpy as np
from scipy.special import logsumexp


def g_target(K, A, s):
    return -A - s * K


def _ess(logw):
    lt = logw - logsumexp(logw)
    return float(np.exp(-logsumexp(2.0 * lt)))


def _estimate(K, A, G, log_alpha, s, t):
    logq = logsumexp(G + log_alpha[None, :], axis=1)
    logw = g_target(K, A, s) - logq
    theta = (logsumexp(logw) - np.log(len(K))) / t
    return theta, _ess(logw)


def _mh_alpha(K, A, G, s, rng, n_mcmc=None):
    """Independent-proposal MH on the pool; alpha_j = fraction of accepted
    states originating from anchor j.  Mirrors compute_mcmc_alpha."""
    N, J = G.shape
    if n_mcmc is None:
        n_mcmc = N
    logq_unif = logsumexp(G - np.log(J), axis=1)
    logw = g_target(K, A, s) - logq_unif
    cur = int(rng.integers(N))
    lr = np.log(rng.random(n_mcmc))
    prop = rng.integers(0, N, size=n_mcmc)
    rec = np.empty(n_mcmc, np.int64)
    for i in range(n_mcmc):
        p = prop[i]
        d = logw[p] - logw[cur]
        if d >= 0 or lr[i] < d:
            cur = p
        rec[i] = cur
    return rec


def scgf_deterministic(pool, s_grid, t):
    K, A, G, origin = pool["K"], pool["A"], pool["G"], pool["origin"]
    J = G.shape[1]
    frac = np.bincount(origin, minlength=J) / len(K)
    la = np.log(np.clip(frac, 1e-300, None))
    out = [_estimate(K, A, G, la, s, t) for s in s_grid]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def scgf_adaptive(pool, s_grid, t, seed=0, n_mcmc=None):
    """MH alpha + resampled sub-pool (the paper's actual estimator)."""
    K, A, G, origin = pool["K"], pool["A"], pool["G"], pool["origin"]
    J = G.shape[1]
    rng = np.random.default_rng(seed)
    idx_by_anchor = [np.where(origin == j)[0] for j in range(J)]
    th, es = [], []
    for s in s_grid:
        rec = _mh_alpha(K, A, G, s, rng, n_mcmc)
        N_acc = np.bincount(origin[rec], minlength=J)
        alpha = N_acc / N_acc.sum()
        # resample sub-pool so its composition matches alpha
        pick = []
        for j in range(J):
            n = int(N_acc[j])
            if n == 0:
                continue
            src = idx_by_anchor[j]
            pick.append(rng.choice(src, size=n, replace=n > len(src)))
        sel = np.concatenate(pick)
        la = np.log(np.clip(alpha, 1e-300, None))
        a, b = _estimate(K[sel], A[sel], G[sel], la, s, t)
        th.append(a); es.append(b)
    return np.array(th), np.array(es)


def scgf_adaptive_noresample(pool, s_grid, t, seed=0, n_mcmc=None):
    """The buggy variant: alpha from MH, but applied to the unresampled pool."""
    K, A, G, origin = pool["K"], pool["A"], pool["G"], pool["origin"]
    J = G.shape[1]
    rng = np.random.default_rng(seed)
    th, es = [], []
    for s in s_grid:
        rec = _mh_alpha(K, A, G, s, rng, n_mcmc)
        alpha = np.bincount(origin[rec], minlength=J) / len(rec)
        la = np.log(np.clip(alpha, 1e-300, None))
        a, b = _estimate(K, A, G, la, s, t)
        th.append(a); es.append(b)
    return np.array(th), np.array(es)


def scgf_single_ref(K, A, s_grid, t, s_ref=0.0):
    """Single rate-rescaled reference (s_ref=0 -> textbook (1/t)log mean e^{-sK})."""
    gref = -s_ref * K - np.exp(-s_ref) * A
    th, es = [], []
    for s in s_grid:
        logw = g_target(K, A, s) - gref
        th.append((logsumexp(logw) - np.log(len(K))) / t)
        es.append(_ess(logw))
    return np.array(th), np.array(es)


def bootstrap_scgf(pool, s_grid, t, n_boot=200, seed=0, estimator="det"):
    """Percentile CIs, resampling trajectories within each anchor."""
    K, A, G, origin = pool["K"], pool["A"], pool["G"], pool["origin"]
    J = G.shape[1]
    idx_by_anchor = [np.where(origin == j)[0] for j in range(J)]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(s_grid)))
    for b in range(n_boot):
        sel = np.concatenate([rng.choice(ix, size=len(ix), replace=True)
                              for ix in idx_by_anchor])
        sub = {"K": K[sel], "A": A[sel], "G": G[sel], "origin": origin[sel]}
        if estimator == "det":
            draws[b] = scgf_deterministic(sub, s_grid, t)[0]
        else:
            draws[b] = scgf_adaptive(sub, s_grid, t, seed=seed + b)[0]
    return np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
