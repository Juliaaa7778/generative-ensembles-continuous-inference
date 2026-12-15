"""
Anchor placement on the s-axis.
===============================

Analog of `kacward_sampling_master/beta.py`, which places temperature anchors
by a fixed-entropy rule using the SPECIFIC HEAT (energy fluctuation):

    ds_entropy = L * sqrt(C_v) / beta * d_beta ,      accumulate until >= DELTA_S.

The paper's spacing metric is sqrt(energy fluctuation).  The clean
generalisation --- and the answer to "does the anchor rule survive without a
Boltzmann energy?" --- is that the metric is sqrt(fluctuation of the quantity
conjugate to the control parameter).  For the counting field s, the conjugate
is the dynamical activity K, whose fluctuation density is chi(s) = theta''(s).
So the s-axis anchor rule is

    d(spacing) = sqrt( chi(s) ) * ds ,                accumulate until >= DELTA.

This is the SAME functional form as the Ising rule with C_v -> chi.  No energy,
no Hamiltonian, no Boltzmann factor is used --- only the tilt s and its
conjugate observable K.
"""

import numpy as np


def select_anchors_by_fluctuation(s_grid, chi, delta=1.0, include_endpoints=True):
    """
    s_grid : dense grid of s values (increasing).
    chi    : theta''(s) on that grid (activity-fluctuation density).
    delta  : target 'distance' between adjacent anchors in the sqrt(chi) metric.
    Returns the selected anchor s-values.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    chi = np.clip(np.asarray(chi, dtype=float), 0.0, None)
    ds = np.diff(s_grid)
    metric = np.sqrt(chi[:-1]) * ds                # incremental "distance"

    anchors = [s_grid[0]]
    acc = 0.0
    for i, m in enumerate(metric):
        acc += m
        if acc >= delta:
            anchors.append(s_grid[i + 1])
            acc = 0.0
    if include_endpoints and anchors[-1] < s_grid[-1] - 1e-9:
        anchors.append(s_grid[-1])
    return np.array(anchors)
