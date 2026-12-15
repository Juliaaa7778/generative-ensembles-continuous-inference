"""
Exact free energy for the 2D Ising model in an external field.

At h = 0 the paper uses Kac-Ward / Kaufman for the ground truth. Neither
survives h != 0, so the field experiment needs transfer matrices instead.

Parameterisation is the natural exponential family

    p~(s) = exp(K * S2(s) + B * S1(s)),   (K, B) = (beta, beta*h),
    S2(s) = sum_<ij> s_i s_j,   S1(s) = sum_i s_i,

so the sufficient statistics are (S2, S1) and nothing here refers to a
physical energy.

Two geometries, both exact and both checked against brute-force enumeration
of all 2^16 configurations at L = 4 (agreement to ~1e-15):

  logZ_obc    open boundaries in both directions -- matches the geometry of
              the paper's OBC experiments. Propagates a log-domain vector over
              the 2^L column states, contracting the inter-column coupling one
              row at a time with a 2x2 kernel, so no 2^L x 2^L matrix is ever
              formed. L=16 costs ~3 s, L=20 ~100 s.

  logZ_torus  periodic in both directions, Z = Tr(T^L) with T of size
              2^L x 2^L. Kept for cross-checks and for the Fisher metric.
"""

import numpy as np
from scipy.special import logsumexp


def column_states(L):
    """All 2^L column configurations as a (2^L, L) +-1 float array."""
    idx = np.arange(1 << L, dtype=np.int64)
    bits = (idx[:, None] >> np.arange(L)[None, :]) & 1
    return (bits * 2 - 1).astype(np.float64)


def _column_stats(L, pbc_within):
    """Intra-column bond sum and magnetisation for every column state."""
    s = column_states(L)
    intra = np.sum(s[:, :-1] * s[:, 1:], axis=1)
    if pbc_within and L > 2:
        intra = intra + s[:, -1] * s[:, 0]
    return intra, s.sum(axis=1)


def logZ_obc(K, B, L):
    """
    log Z with open boundaries in both directions.

    The inter-column weight exp(K * sum_i a_i b_i) factorises over rows, so a
    full column-to-column step is L independent 2x2 contractions on the bit
    axes of the 2^L-vector. Everything stays in the log domain.
    """
    intra, mag = _column_stats(L, pbc_within=False)
    logv = K * intra + B * mag
    # kernel[a, b] = K * s_a * s_b with bit 0 -> spin -1, bit 1 -> spin +1
    logk = np.array([[K, -K], [-K, K]], dtype=np.float64)
    for _ in range(L - 1):
        w = logv.reshape([2] * L)
        for i in range(L):
            w = np.moveaxis(w, i, -1)
            shape = w.shape
            out = logsumexp(w.reshape(-1, 2)[:, :, None] + logk[None, :, :], axis=1)
            w = np.moveaxis(out.reshape(shape), -1, i)
        logv = w.reshape(-1) + K * intra + B * mag
    return float(logsumexp(logv))


def log_transfer_matrix(K, B, L, pbc_within=True):
    """
    log T[a, b] for adjacent columns, with the intra-column and field terms
    split symmetrically between the two columns so that T is symmetric.
    """
    s = column_states(L)
    intra, mag = _column_stats(L, pbc_within)
    inter = s @ s.T
    return (K * (0.5 * (intra[:, None] + intra[None, :]) + inter)
            + B * 0.5 * (mag[:, None] + mag[None, :]))


def logZ_torus(K, B, L, pbc_within=True):
    """log Tr(T^L) with explicit rescaling at every product to avoid overflow."""
    logT = log_transfer_matrix(K, B, L, pbc_within)
    c = logT.max()
    T = np.exp(logT - c)
    M = T.copy()
    log_scale = c
    for _ in range(L - 1):
        M = M @ T
        nrm = np.abs(M).max()
        if nrm <= 0 or not np.isfinite(nrm):
            raise FloatingPointError("transfer matrix product underflowed")
        M /= nrm
        log_scale += np.log(nrm) + c
    return float(np.log(np.trace(M)) + log_scale)


# backwards-compatible alias for the field_field scripts
logZ_torus_stable = logZ_torus


def logZ(K, B, L, boundary="OBC"):
    """Dispatch on boundary condition."""
    if boundary == "OBC":
        return logZ_obc(K, B, L)
    if boundary == "PBC":
        return logZ_torus(K, B, L)
    raise ValueError(f"unknown boundary {boundary}")


def observables_exact(K, B, L, boundary="OBC", eps=2e-4):
    """
    Exact f, m and chi by central differences of log Z in the natural
    parameters. m = d logZ / dB / N and chi = K * d m / dB * N are the exact
    counterparts of the reweighted-moment estimators, so this is the reference
    for the derivative-free claim (the reference differentiates; the estimator
    does not).
    """
    N = L * L
    lz = logZ(K, B, L, boundary)
    lzp = logZ(K, B + eps, L, boundary)
    lzm = logZ(K, B - eps, L, boundary)
    m = (lzp - lzm) / (2 * eps) / N
    d2 = (lzp - 2 * lz + lzm) / eps ** 2      # = Var[S1]
    chi = K * d2 / N
    return dict(logZ=lz, f=-lz / (K * N), m=m, chi=chi)
