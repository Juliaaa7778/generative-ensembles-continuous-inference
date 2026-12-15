"""
Anchor placement for the 3D Ising model.

The paper's rule is unchanged, which is the whole point. Anchors are equispaced in
the cumulative Fisher arc length

    D(beta) = int sigma_E(beta') dbeta',   sigma_E^2 = Var[S2] = d^2 log Z / dK^2,

so the only 3D-specific ingredient is where Var[S2] comes from. Here it is the
exact second derivative of the transfer-matrix log Z, by central differences, so
placement needs no pilot sampling at these sizes. In general it would come from
short pilot runs exactly as in 2D.

Note what does change numerically: the 3D critical point is beta_c ~ 0.2216 rather
than 0.4407, and sigma_E grows like sqrt(N) with three bond directions instead of
two, so at matched L the 3D lattice demands more anchors than the 2D one. That is a
statement about the target family, not about the rule.
"""

import argparse

import numpy as np

from tm_ising3d import logZ_3d

BETA_C_3D = 0.221654   # Ferrenberg-Landau, infinite-volume 3D simple cubic


def sigma_E(K, L, boundary="PBC", eps=1e-3, device="cuda"):
    """sqrt(Var[S2]) at natural parameter K, from d^2 log Z / dK^2."""
    f = lambda k: logZ_3d(k, 0.0, L, boundary, device=device)
    d2 = (f(K + eps) - 2.0 * f(K) + f(K - eps)) / eps ** 2
    return float(np.sqrt(max(d2, 0.0)))


def arc_length_table(L, beta_min, beta_max, n_grid=81, boundary="PBC",
                     device="cuda", verbose=False):
    """Cumulative D(beta) on a dense grid, by trapezoid on sigma_E."""
    betas = np.linspace(beta_min, beta_max, n_grid)
    sig = np.empty(n_grid)
    for i, b in enumerate(betas):
        sig[i] = sigma_E(float(b), L, boundary, device=device)
        if verbose:
            print(f"  beta={b:.4f}  sigma_E={sig[i]:.4f}")
    D = np.concatenate([[0.0], np.cumsum(0.5 * (sig[1:] + sig[:-1]) * np.diff(betas))])
    return betas, sig, D


def place_anchors(L, beta_min=0.10, beta_max=0.50, ds=1.0, n_grid=81,
                  boundary="PBC", device="cuda", verbose=False):
    """
    Anchors equispaced by ds in cumulative arc length D, endpoints included.

    ds = 1.0 reproduces the paper's setting: adjacent anchors sit within one energy
    standard deviation of each other, i.e. |delta beta| <= 1 / sigma_E.
    """
    betas, sig, D = arc_length_table(L, beta_min, beta_max, n_grid, boundary,
                                     device, verbose)
    total = D[-1]
    n_anchor = max(2, int(np.floor(total / ds)) + 1)
    targets = np.linspace(0.0, total, n_anchor)
    anchors = np.interp(targets, D, betas)
    return anchors, dict(total_arc=total, n_anchor=n_anchor, betas=betas,
                         sigma=sig, D=D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--beta_min", type=float, default=0.10)
    ap.add_argument("--beta_max", type=float, default=0.50)
    ap.add_argument("--ds", type=float, default=1.0)
    ap.add_argument("--n_grid", type=int, default=81)
    ap.add_argument("--boundary", type=str, default="PBC", choices=["PBC", "OBC"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    anchors, info = place_anchors(a.L, a.beta_min, a.beta_max, a.ds, a.n_grid,
                                  a.boundary, a.device, a.verbose)
    print(f"L={a.L} {a.boundary}  total arc length D = {info['total_arc']:.3f}"
          f"  ->  K = {len(anchors)} anchors at ds={a.ds}")
    print(f"beta_c(3D, bulk) = {BETA_C_3D:.6f}")
    print("anchors:", np.array2string(anchors, precision=4, max_line_width=100))
    gaps = np.diff(anchors)
    print(f"spacing: min={gaps.min():.4f} max={gaps.max():.4f} "
          f"(tightest near the transition, as intended)")
    if a.out:
        np.savetxt(a.out, anchors, fmt="%.8f")
        print(f"written to {a.out}")


if __name__ == "__main__":
    main()
