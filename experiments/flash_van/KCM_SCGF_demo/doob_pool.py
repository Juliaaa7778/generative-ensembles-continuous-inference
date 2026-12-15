"""
Doob-anchor trajectory pool.
============================

The `build_multi_anchor_pool` in build_trajectory_pool.py samples every anchor
from a *rate-rescaled* process (all rates x e^{-s}).  That leaves the jump
chain untouched and only stretches holding times, so those "anchors" carry no
covering power: their trajectories look like the bare dynamics no matter what
s_j is.  Empirically the effective sample size stays in the single digits at
s = -1 even with 1.2e5 trajectories.

The correct dynamical counterpart of "a model trained at anchor beta_j" is the
Doob (auxiliary) tilted process, whose typical trajectories ARE the typical
trajectories of the s_j-tilted path ensemble.  See KCM1D.doob_process.

Because the eigen-identity gives R^D_j(x) = escape(x) + theta_j in closed form,
the time-integrated Doob escape is A(omega) + theta_j * t.  So each trajectory
needs to cache only THREE scalars --- (K, A, x_T) --- and is then analytically
reweightable to any target s*, for every anchor at once:

    g_target(omega; s*)  = -A - s* K
    g_ref   (omega; s_j) = -s_j K - A + log ell_j(x_T) - log ell_j(x_0)
                           - theta_j t

The s-independent jump-chain log-probability C(omega) cancels between target
and mixture denominator, exactly as in the rate-rescaled case.
"""

import numpy as np


def doob_trajectory(kcm, t_max, targets, rates, esc_d, rng):
    """One trajectory of the Doob process; returns (K, A, final_pos)."""
    pos = kcm.init_pos
    tcur = 0.0
    K = 0
    A = 0.0
    while True:
        r = esc_d[pos]
        if r <= 0:
            A += kcm.escape[pos] * (t_max - tcur)
            break
        tau = rng.exponential(1.0 / r)
        if tcur + tau >= t_max:
            A += kcm.escape[pos] * (t_max - tcur)
            break
        A += kcm.escape[pos] * tau
        tcur += tau
        rt = rates[pos]
        c = np.cumsum(rt)
        pos = int(targets[pos][np.searchsorted(c, rng.random() * c[-1])])
        K += 1
    return K, A, pos


def build_doob_pool(kcm, t_max, n_per, s_anchors, seed=0):
    """
    Sample n_per trajectories from the Doob process at each anchor in
    s_anchors.  Returns a pool dict holding (K, A, final_pos, origin) plus the
    per-anchor reference log-densities G (shape (M, J)) needed by the
    estimator.
    """
    s_anchors = np.asarray(s_anchors, dtype=float)
    J = len(s_anchors)
    thetas = np.empty(J)
    ells = []
    procs = []
    for j, sj in enumerate(s_anchors):
        th, ell, tg, rt, esc = kcm.doob_process(sj)
        thetas[j] = th
        ells.append(ell)
        procs.append((tg, rt, esc))

    Ks, As, Fs, orig = [], [], [], []
    for j in range(J):
        tg, rt, esc = procs[j]
        rng = np.random.default_rng(seed + 1000 * j)
        for _ in range(n_per):
            K, A, f = doob_trajectory(kcm, t_max, tg, rt, esc, rng)
            Ks.append(K); As.append(A); Fs.append(f); orig.append(j)

    K = np.array(Ks, float); A = np.array(As, float)
    F = np.array(Fs, np.int64); origin = np.array(orig, np.int64)

    # reference log-densities (reduced: C(omega) dropped)
    G = np.empty((len(K), J))
    for j in range(J):
        lg = np.log(ells[j])
        G[:, j] = (-s_anchors[j] * K - A
                   + lg[F] - lg[kcm.init_pos] - thetas[j] * t_max)

    return {"K": K, "A": A, "final_pos": F, "origin": origin,
            "s_anchors": s_anchors, "G": G, "thetas": thetas,
            "meta": {"t_max": t_max, "model": kcm.model, "L": kcm.L, "c": kcm.c,
                     "n_per": n_per, "sampler": "doob"}}
