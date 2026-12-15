"""
Anchor placement on the s-axis, with the extensivity factor restored.

The paper's rule (kacward_sampling_master/beta.py) accumulates

    d(spacing) = L * sqrt(C_v) / beta * d(beta)

where L is the EXTENSIVITY of the system.  Two substitutions carry it to the
counting-field axis, and both are forced by the same KL computation:

  * the conjugate fluctuation C_v (energy) -> chi(s) = theta''(s) (activity);
  * the extensivity L -> the trajectory duration t, because the KL between
    neighbouring tilted path measures is  KL ~ (t/2) * chi(s) * (ds)^2.

Dropping the t makes the anchor count insensitive to trajectory length, which
is wrong: longer trajectories need DENSER anchors.
"""

import numpy as np


def select_anchors(s_grid, chi, t, delta=1.0, use_t=True, include_endpoints=True):
    s_grid = np.asarray(s_grid, float)
    chi = np.clip(np.asarray(chi, float), 0.0, None)
    w = (t * chi) if use_t else chi
    metric = np.sqrt(w[:-1]) * np.diff(s_grid)
    anchors, acc = [s_grid[0]], 0.0
    for i, m in enumerate(metric):
        acc += m
        if acc >= delta:
            anchors.append(s_grid[i + 1]); acc = 0.0
    if include_endpoints and anchors[-1] < s_grid[-1] - 1e-9:
        anchors.append(s_grid[-1])
    return np.array(anchors)
