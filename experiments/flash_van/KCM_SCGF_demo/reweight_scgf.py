"""
SCGF estimation by analytic reweighting of a trajectory pool.
=============================================================

Analog of `free_energy_surface.py` (which reweights cached configs in beta to
get the free energy).  Here we reweight cached *trajectories* in the counting
field s to get the SCGF.

Core identity (see build_trajectory_pool.py for the derivation)
---------------------------------------------------------------
Store per trajectory only  K (activity)  and  A (time-integrated bare escape).
The s-independent jump-chain log-prob C(omega) cancels between the target
integrand and every reference, so define the two reduced log-quantities:

    g_target(omega; s*) = -A - s* * K                      # log[ p_0 e^{-s*K} ] - C
    g_ref  (omega; s_j) = -s_j * K - e^{-s_j} * A          # log p_{s_j}          - C

Then the dynamical partition function is a self-normalised IS average:

    Z_t(s*)  =  E_{q_mix}[ exp( g_target - log q_mix ) ],
    log q_mix(omega) = logsumexp_j ( log alpha_j + g_ref(omega; s_j) )

and the SCGF is        theta(s*) = (1/t) * log Z_t(s*).

Single-reference special case (one anchor at s_ref):
    log w = g_target(s*) - g_ref(s_ref)
          = -(s* - s_ref) K - (1 - e^{-s_ref}) A
    and for s_ref = 0 this collapses to the textbook estimator
        Z_t(s*) = mean( e^{-s* K} ),   theta(s*) = (1/t) log mean(e^{-s*K}).
"""

import numpy as np
from scipy.special import logsumexp


# ------------------------------------------------------------------
#  Reduced log-quantities
# ------------------------------------------------------------------
def g_target(K, A, s_star):
    return -A - s_star * K


def g_ref(K, A, s_j):
    return -s_j * K - np.exp(-s_j) * A


# ------------------------------------------------------------------
#  Single-reference SCGF  (headline demo: one anchor, analytic reweight)
# ------------------------------------------------------------------
def scgf_single_ref(pool, s_grid, t):
    """
    pool : dict with arrays K, A and meta['s_ref'].
    Returns theta_hat(s_grid) and the per-s effective sample size ESS(s).
    """
    K = pool["K"]; A = pool["A"]
    s_ref = pool["meta"]["s_ref"]
    M = len(K)

    theta = np.empty_like(s_grid, dtype=float)
    ess = np.empty_like(s_grid, dtype=float)
    for i, s in enumerate(s_grid):
        logw = g_target(K, A, s) - g_ref(K, A, s_ref)     # (M,)
        logZ = logsumexp(logw) - np.log(M)
        theta[i] = logZ / t
        # normalised-weight ESS
        logw_t = logw - logsumexp(logw)
        ess[i] = np.exp(-logsumexp(2.0 * logw_t))
    return theta, ess


# ------------------------------------------------------------------
#  Adaptive mixture (MH-AMIS-style) SCGF over multiple anchors
# ------------------------------------------------------------------
def _mh_alpha(pool, s_star, n_mcmc=None, rng=None):
    """
    Independent-proposal Metropolis-Hastings on the multi-anchor pool to
    estimate mixture coefficients alpha_j(s*), exactly mirroring
    `compute_mcmc_alpha` in free_energy_surface.py.  The stationary target of
    the chain is proportional to the (uniform-mixture) importance weight, and
    alpha_j = (# accepted states whose origin anchor is j) / n_mcmc.
    """
    K = pool["K"]; A = pool["A"]; origin = pool["origin"]
    s_anchors = pool["s_anchors"]
    J = len(s_anchors)
    N = len(K)
    if n_mcmc is None:
        n_mcmc = N
    if rng is None:
        rng = np.random.default_rng()

    # base uniform-mixture proposal density (reduced log)
    logq_unif = logsumexp(
        np.stack([g_ref(K, A, s_anchors[j]) for j in range(J)], axis=1)
        - np.log(J), axis=1)                                     # (N,)
    logw = g_target(K, A, s_star) - logq_unif                    # (N,)

    cur = rng.integers(N)
    lr = np.log(rng.random(n_mcmc))
    prop = rng.integers(0, N, size=n_mcmc)
    rec = np.empty(n_mcmc, dtype=np.int64)
    for i in range(n_mcmc):
        p = prop[i]
        d = logw[p] - logw[cur]
        if d >= 0 or lr[i] < d:
            cur = p
        rec[i] = cur

    lab = origin[rec]
    N_acc = np.bincount(lab, minlength=J)
    alpha = N_acc / n_mcmc
    return alpha


def scgf_adaptive(pool, s_grid, t, n_mcmc=None, seed=0):
    """
    Adaptive-mixture SCGF estimate over a multi-anchor pool.
    Returns theta_hat(s_grid) and ESS(s_grid).
    """
    K = pool["K"]; A = pool["A"]
    s_anchors = pool["s_anchors"]
    J = len(s_anchors)
    M = len(K)
    rng = np.random.default_rng(seed)

    # Precompute reference reduced log-densities for every anchor: (M, J)
    G = np.stack([g_ref(K, A, s_anchors[j]) for j in range(J)], axis=1)

    theta = np.empty_like(s_grid, dtype=float)
    ess = np.empty_like(s_grid, dtype=float)
    for i, s in enumerate(s_grid):
        alpha = _mh_alpha(pool, s, n_mcmc=n_mcmc, rng=rng)
        log_alpha = np.log(np.clip(alpha, 1e-300, None))
        logq_mix = logsumexp(G + log_alpha[None, :], axis=1)      # (M,)
        logw = g_target(K, A, s) - logq_mix
        logZ = logsumexp(logw) - np.log(M)
        theta[i] = logZ / t
        logw_t = logw - logsumexp(logw)
        ess[i] = np.exp(-logsumexp(2.0 * logw_t))
    return theta, ess
