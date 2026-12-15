"""
1D Kinetically Constrained Models (KCM): FA and East.
====================================================

This module provides the *physics* for the SCGF demo, playing the role that
`hamiltonian_ising.py` plays in the main paper --- except that here the object
we tilt is a **dynamical activity K** (total number of spin flips along a
trajectory), not a static energy E(x).

Key design points
------------------
* Site 0 is pinned UP (ergodicity-restoring boundary, as in DPT).  Because no
  flip ever touches site 0, the dynamics is confined to the "site-0-up" SECTOR
  of 2^{L-1} configurations.  We enumerate ONLY that sector: this both halves
  the state count and, crucially, removes the frozen/absorbing configurations
  of the unreachable sector that would otherwise pollute the spectrum of W_s.

* Facilitation f_i:  FA -> n_{i-1}+n_{i+1};  East -> n_{i-1}.
* Flip rates (x f_i):  up 0->1 at c,  down 1->0 at 1-c.
* Activity K = number of flips.  Tilt multiplies off-diagonal rates by e^{-s}
  (same convention as Tang et al. DPT, which writes e^{-lambda}).

Ground-truth SCGF (two flavours)
--------------------------------
* scgf_finite_time(s, t):  theta_t(s) = (1/t) log [ 1^T exp(t W_s) e_{x0} ].
  This is EXACTLY what the trajectory estimator targets (Feynman-Kac), so it is
  the primary baseline --- agreement is a clean check of the reweighting.
* scgf_eig(s):  theta_inf(s) = leading eigenvalue of W_s (the long-time SCGF
  the physics literature reports).  theta_t -> theta_inf as t grows.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import expm


class KCM1D:
    def __init__(self, L=8, model="FA", c=0.5):
        assert model in ("FA", "East")
        self.L = L
        self.model = model
        self.c = float(c)

        # Enumerate the reachable sector: all configs with site 0 up (bit0=1).
        self.states = [idx for idx in range(1 << L) if (idx & 1)]
        self.n = len(self.states)                       # 2^{L-1}
        self.pos = {idx: p for p, idx in enumerate(self.states)}
        # Initial condition x0 = only site 0 up (all others down) -> index 1.
        self.init_pos = self.pos[1]
        self._build_transition_table()

    # ---- index <-> config ----
    def idx_to_config(self, idx):
        return np.array([(idx >> i) & 1 for i in range(self.L)], dtype=np.int8)

    def _facilitation(self, cfg, i):
        if self.model == "FA":
            f = 0
            if i - 1 >= 0:
                f += cfg[i - 1]
            if i + 1 < self.L:
                f += cfg[i + 1]
            return f
        else:  # East
            return cfg[i - 1] if i - 1 >= 0 else 0

    def _build_transition_table(self):
        c = self.c
        self.trans = [[] for _ in range(self.n)]     # list of (target_pos, rate)
        self.escape = np.zeros(self.n)
        for p, idx in enumerate(self.states):
            cfg = self.idx_to_config(idx)
            resc = 0.0
            for i in range(1, self.L):               # site 0 frozen up
                f = self._facilitation(cfg, i)
                if f == 0:
                    continue
                rate = f * (c if cfg[i] == 0 else (1.0 - c))
                if rate <= 0:
                    continue
                tgt_idx = idx ^ (1 << i)             # flip bit i (keeps bit0=1)
                self.trans[p].append((self.pos[tgt_idx], rate))
                resc += rate
            self.escape[p] = resc

    # ---------------------------------------------------------------
    #  Tilted generator W_s  (dense; sector is small)
    # ---------------------------------------------------------------
    def tilted_generator(self, s):
        e_s = np.exp(-s)
        W = np.zeros((self.n, self.n))
        for x in range(self.n):
            for (y, rate) in self.trans[x]:
                W[y, x] += e_s * rate
            W[x, x] -= self.escape[x]
        return W

    def scgf_eig(self, s):
        """Long-time SCGF: largest-real-part eigenvalue of W_s."""
        W = self.tilted_generator(s)
        if self.n <= 1024:
            w = np.linalg.eigvals(W)
        else:
            w = spla.eigs(sp.csc_matrix(W), k=1, which="LR",
                          return_eigenvectors=False, maxiter=5000)
        return float(np.max(w.real))

    def scgf_finite_time(self, s, t):
        """
        Exact finite-time SCGF:  theta_t(s) = (1/t) log( 1^T exp(t W_s) e_{x0} ).
        This is precisely E_{x0}[e^{-s K(t)}] under the bare dynamics, so it is
        the exact target of the single-reference (s_ref=0) estimator.
        """
        W = self.tilted_generator(s)
        v = expm(t * W)[:, self.init_pos]      # exp(tW_s) applied to e_{x0}
        Zt = float(np.sum(v))
        return np.log(Zt) / t

    # ---------------------------------------------------------------
    #  Fluctuation of the conjugate observable (activity), on the
    #  finite-time SCGF --- the s-axis analog of the specific heat.
    # ---------------------------------------------------------------
    def activity_and_fluctuation(self, s_grid, t, h=1e-3, use_eig=False):
        f = self.scgf_eig if use_eig else (lambda s: self.scgf_finite_time(s, t))
        theta = np.array([f(s) for s in s_grid])
        kf, chi = [], []
        for s in s_grid:
            tp, tm, t0 = f(s + h), f(s - h), f(s)
            kf.append(-(tp - tm) / (2 * h))            # k(s) = -theta'(s)
            chi.append((tp - 2 * t0 + tm) / (h * h))   # chi(s) = theta''(s)
        return theta, np.array(kf), np.array(chi)


    # ---------------------------------------------------------------
    #  Doob / auxiliary tilted process at a given s.
    #
    #  This is the dynamical counterpart of "a model trained at anchor
    #  temperature beta_j": its typical trajectories ARE the typical
    #  trajectories of the s-tilted path ensemble.  (Merely rescaling every
    #  rate by e^{-s} does NOT do this: it leaves the jump chain unchanged and
    #  only stretches holding times, so it has no covering power.)
    #
    #  Construction: let ell be the positive left eigenvector of W_s with
    #  eigenvalue theta = theta_inf(s), i.e.  W_s^T ell = theta ell.  Then
    #      w^D_{x->y}(s) = ell(y) e^{-s} w_{x->y} / ell(x)
    #  is a bona-fide generator, and the eigen-identity gives the escape rate
    #  in closed form:
    #      R^D(x) = sum_y w^D_{x->y} = escape(x) + theta.
    #  So the time-integrated Doob escape is just A(omega) + theta*t, and a
    #  trajectory needs to store only (K, A, x_T) to be analytically
    #  reweightable to any target s*:
    #
    #      log p^D_{s_j}(omega) = C(omega) - s_j K - A
    #                             + log ell_j(x_T) - log ell_j(x_0) - theta_j t
    #
    #  with the s-independent jump-chain term C(omega) cancelling against the
    #  target, exactly as in the rate-rescaled case.
    # ---------------------------------------------------------------
    def doob_tilt(self, s):
        """Return (theta_inf(s), ell) with ell the positive left eigenvector."""
        W = self.tilted_generator(s)
        ev, evec = np.linalg.eig(W.T)
        k = int(np.argmax(ev.real))
        ell = np.abs(evec[:, k].real)
        ell = np.clip(ell, 1e-300, None)
        ell = ell / ell.max()
        return float(ev[k].real), ell

    def doob_process(self, s):
        """
        Return (theta, ell, targets, rates, escape_doob) describing the
        Doob-transformed jump process at tilt s.
        """
        theta, ell = self.doob_tilt(s)
        e_s = np.exp(-s)
        targets, rates = [], []
        for x in range(self.n):
            tg = np.array([y for (y, _) in self.trans[x]], dtype=np.int64)
            rt = np.array([ell[y] * e_s * r / ell[x] for (y, r) in self.trans[x]])
            targets.append(tg)
            rates.append(rt)
        esc_d = self.escape + theta
        return theta, ell, targets, rates, esc_d
