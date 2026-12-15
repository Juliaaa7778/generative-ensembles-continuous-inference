"""
Anchor placement on the (K, B) parameter manifold via the Fisher metric.

The paper's 1D rule -- anchors equispaced along int sigma_E dbeta -- is the arc
length of the 1x1 Fisher metric of the family p~(s) = exp(K * S2(s)), since
g_KK = Var[S2]. With a field the family is two-parameter,

    p~(s) = exp(K * S2(s) + B * S1(s)),   (K, B) = (beta, beta*h),

the sufficient statistics are (S2, S1), and the Fisher information is their
covariance,

    g(K, B) = Cov[(S2, S1)] = Hessian of log Z wrt (K, B)      (2x2, PSD).

No physical energy enters: g is the covariance of d/dlambda log p~, which
autodiff supplies for any parameterised family. So "equispaced in arc length"
generalises to "an approximately equispaced net in the Riemann metric g",
implemented as greedy farthest-point sampling under

    d(x, y)^2 ~ (x - y)^T g((x+y)/2) (x - y),

the standard first-order approximation, which reduces exactly to the 1D rule
when B is held at 0.

Here g comes from exact transfer-matrix second derivatives of log Z, so the
placement needs no sampling at these sizes. In general it would come from short
pilot runs, exactly as sigma_E does in the 1D case.
"""

import numpy as np

from tm_field import logZ


def fisher_metric(K, B, L, boundary="OBC", eps=2e-4):
    """g = [[Var S2, Cov(S2,S1)], [Cov(S2,S1), Var S1]] by central differences."""
    def lz(k, b):
        return logZ(k, b, L, boundary)

    c = lz(K, B)
    gKK = (lz(K + eps, B) - 2 * c + lz(K - eps, B)) / eps ** 2
    gBB = (lz(K, B + eps) - 2 * c + lz(K, B - eps)) / eps ** 2
    gKB = (lz(K + eps, B + eps) - lz(K + eps, B - eps)
           - lz(K - eps, B + eps) + lz(K - eps, B - eps)) / (4 * eps ** 2)
    g = np.array([[gKK, gKB], [gKB, gBB]], dtype=np.float64)
    g = 0.5 * (g + g.T)
    w, V = np.linalg.eigh(g)
    return (V * np.maximum(w, 0.0)) @ V.T


def metric_field(K_grid, B_grid, L, boundary="OBC", cache_path=None,
                 verbose=False, n_workers=None):
    """Evaluate g on a (K, B) mesh, optionally in parallel over rows."""
    out = np.empty((K_grid.size, B_grid.size, 2, 2))
    if n_workers and n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {}
            for i, K in enumerate(K_grid):
                for j, B in enumerate(B_grid):
                    futs[ex.submit(fisher_metric, float(K), float(B), L,
                                   boundary)] = (i, j)
            done = 0
            for fu in as_completed(futs):
                i, j = futs[fu]
                out[i, j] = fu.result()
                done += 1
                if verbose and done % 25 == 0:
                    print(f"    metric {done}/{len(futs)}", flush=True)
    else:
        for i, K in enumerate(K_grid):
            for j, B in enumerate(B_grid):
                out[i, j] = fisher_metric(float(K), float(B), L, boundary)
            if verbose:
                print(f"    metric row {i+1}/{K_grid.size} (K={K:.4f})", flush=True)
    if cache_path:
        np.save(cache_path, out)
    return out


def _lookup(pt, K_grid, B_grid, metrics):
    """Nearest-node metric lookup; the mesh is fine enough that this suffices."""
    i = int(np.abs(K_grid - pt[0]).argmin())
    j = int(np.abs(B_grid - pt[1]).argmin())
    return metrics[i, j]


def fisher_distance(x, y, K_grid, B_grid, metrics):
    """First-order Fisher distance between two points in (K, B)."""
    d = np.asarray(y, float) - np.asarray(x, float)
    mid = 0.5 * (np.asarray(x, float) + np.asarray(y, float))
    return float(np.sqrt(max(d @ _lookup(mid, K_grid, B_grid, metrics) @ d, 0.0)))


def greedy_farthest_point(candidates, n_anchors, K_grid, B_grid, metrics,
                          seed_idx=None):
    """
    Greedy farthest-point sampling under the Fisher metric: repeatedly add the
    candidate whose distance to the nearest chosen anchor is largest. Yields an
    approximately equispaced net, the 2D analogue of equal arc length.
    """
    cand = np.asarray(candidates, dtype=np.float64)
    n = cand.shape[0]
    if seed_idx is None:
        vol = [np.sqrt(max(np.linalg.det(_lookup(c, K_grid, B_grid, metrics)), 0.0))
               for c in cand]
        seed_idx = int(np.argmax(vol))
    chosen = [seed_idx]
    dmin = np.array([fisher_distance(cand[seed_idx], cand[k], K_grid, B_grid, metrics)
                     for k in range(n)])
    while len(chosen) < n_anchors:
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dn = np.array([fisher_distance(cand[nxt], cand[k], K_grid, B_grid, metrics)
                       for k in range(n)])
        dmin = np.minimum(dmin, dn)
    return cand[chosen], np.array(chosen)


def corner_seeded_anchors(K_lo, K_hi, B_lo, B_hi, n_anchors, K_grid, B_grid,
                          metrics, candidates):
    """
    Farthest-point net with the four corners of the box pre-selected.

    Pure farthest-point sampling can leave the boundary of the region thinly
    covered, and the estimator is interpolative -- targets outside the anchor
    hull lose the bilateral overlap that drives the variance reduction (the
    paper makes the same point about beta_min / beta_max). Seeding the corners
    guarantees the whole box is bracketed; the metric then places the interior.
    """
    cand = np.asarray(candidates, dtype=np.float64)
    corners = [(K_lo, B_lo), (K_lo, B_hi), (K_hi, B_lo), (K_hi, B_hi)]
    chosen = []
    for c in corners:
        chosen.append(int(np.argmin(np.sum((cand - np.array(c)) ** 2, axis=1))))
    chosen = list(dict.fromkeys(chosen))
    dmin = np.full(cand.shape[0], np.inf)
    for c in chosen:
        dn = np.array([fisher_distance(cand[c], cand[k], K_grid, B_grid, metrics)
                       for k in range(cand.shape[0])])
        dmin = np.minimum(dmin, dn)
    while len(chosen) < n_anchors:
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dn = np.array([fisher_distance(cand[nxt], cand[k], K_grid, B_grid, metrics)
                       for k in range(cand.shape[0])])
        dmin = np.minimum(dmin, dn)
    return cand[chosen], np.array(chosen)


def symmetric_anchors(K_lo, K_hi, B_hi, n_anchors, K_grid, B_grid, metrics,
                      cand_K=51, cand_B=21):
    """
    Fisher net that respects the exact (K, B) -> (K, -B) symmetry of the family.

    p~ is invariant under B -> -B combined with a global spin flip, so the
    metric obeys g(K, -B) = R g(K, B) R with R = diag(1, -1) and any principled
    net should be mirror-symmetric. Placing freely over the full box instead
    gives a lopsided set (an artefact of greedy tie-breaking, not of the
    geometry), which would be indefensible on a symmetric problem. So we place
    on the half-plane B >= 0 and mirror, keeping the B = 0 anchors unduplicated.
    """
    cand = np.array([[k, b]
                     for k in np.linspace(K_lo, K_hi, cand_K)
                     for b in np.linspace(0.0, B_hi, cand_B)])
    # half of the budget, counting mirrored pairs as two
    n_half = int(np.ceil(n_anchors / 2)) + 2
    half, _ = corner_seeded_anchors(K_lo, K_hi, 0.0, B_hi, n_half,
                                   K_grid, B_grid, metrics, cand)
    pts = []
    for k, b in half:
        pts.append((k, b))
        if abs(b) > 1e-12:
            pts.append((k, -b))
    pts = np.array(pts)
    # trim to the requested count, dropping whole mirror pairs from the end
    if pts.shape[0] > n_anchors:
        keep, seen = [], 0
        for i in range(0, pts.shape[0]):
            if seen >= n_anchors:
                break
            keep.append(i)
            seen += 1
        pts = pts[keep]
    return pts


def uniform_grid_anchors(K_lo, K_hi, B_lo, B_hi, n_anchors):
    """Naive metric-free baseline: a roughly square uniform lattice in (K, B)."""
    nk = int(round(np.sqrt(n_anchors)))
    nb = int(np.ceil(n_anchors / nk))
    pts = np.array([[k, b] for k in np.linspace(K_lo, K_hi, nk)
                    for b in np.linspace(B_lo, B_hi, nb)])
    return pts[:n_anchors]
