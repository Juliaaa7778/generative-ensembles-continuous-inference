"""
Exact reference observables for the 3D Ising model, from the transfer matrix.

There is no closed form in 3D, so every reference here is a finite difference of
the numerically exact log Z from tm_ising3d.py:

    <E>/N  = -(d log Z / dK) / N          with E = -S2
    Cv/N   = K^2 * (d^2 log Z / dK^2) / N

Because log Z itself is exact to ~1e-15, central differences with a moderate eps
give references far more accurate than the sampling error we are testing against.
Reported errors on Cv should be read with the eps-induced truncation in mind, which
is why eps is exposed and the default is conservative.
"""

import argparse

import numpy as np

from tm_ising3d import logZ_3d


def exact_curves(betas, L, boundary="PBC", eps=1e-3, device="cuda", verbose=False):
    """Returns dict of arrays: logZ, f, E_per_site, Cv_per_site."""
    N = L ** 3
    out = {k: np.empty(len(betas)) for k in ("logZ", "f", "E", "Cv")}
    for i, b in enumerate(betas):
        b = float(b)
        c = logZ_3d(b, 0.0, L, boundary, device=device)
        p = logZ_3d(b + eps, 0.0, L, boundary, device=device)
        m = logZ_3d(b - eps, 0.0, L, boundary, device=device)
        d1 = (p - m) / (2 * eps)
        d2 = (p - 2 * c + m) / eps ** 2
        out["logZ"][i] = c
        out["f"][i] = -c / (b * N)
        out["E"][i] = -d1 / N
        out["Cv"][i] = b ** 2 * d2 / N
        if verbose:
            print(f"  beta={b:.4f} f={out['f'][i]:.6f} E={out['E'][i]:+.6f} "
                  f"Cv={out['Cv'][i]:.6f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--boundary", type=str, default="PBC", choices=["PBC", "OBC"])
    ap.add_argument("--beta_min", type=float, default=0.10)
    ap.add_argument("--beta_max", type=float, default=0.50)
    ap.add_argument("--n", type=int, default=41)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args()

    betas = np.linspace(a.beta_min, a.beta_max, a.n)
    c = exact_curves(betas, a.L, a.boundary, a.eps, a.device, verbose=True)
    i = int(np.argmax(c["Cv"]))
    print(f"\nCv peak at beta = {betas[i]:.4f} (bulk beta_c = 0.221654); "
          f"finite-size shift is expected at L={a.L}")
    if a.out:
        np.savetxt(a.out, np.column_stack([betas, c["logZ"], c["f"], c["E"], c["Cv"]]),
                   header="beta logZ f E_per_site Cv_per_site")
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
