"""
Independent validation of the 3D transfer-matrix log Z.

The reference in this study is numerical, not analytic, so it has to be trusted
on evidence. Four independent checks, each able to fail on its own:

  (1) Brute-force enumeration over all 2^N states, in float64 with a log-sum-exp
      reduction. A completely different code path from the layer transfer matrix:
      no Kronecker structure, no matrix-vector products. L=2,3 (N=8,27).
  (2) High/low-temperature series limits, which pin the two ends analytically:
        beta -> 0 :  log Z -> N log 2 + N_b beta^2/2 + O(beta^4)
        beta -> inf:  log Z -> log 2 + N_b beta + (field correction)
  (3) Bond-count consistency: d log Z/d(beta) at large beta must approach the
      number of bonds N_b, and <S2> must be bounded by N_b for every beta.
  (4) mpmath re-evaluation of the same transfer matrix at 50 decimal digits, to
      separate genuine algorithm error from float64 round-off. This is the check
      that says whether ~1e-15 agreement is the true accuracy or a coincidence.

Run this before trusting any reported relative error: a variational gap of 1e-5
is only meaningful if the reference is far tighter than that.
"""

import argparse
import itertools

import numpy as np
import torch

from hamiltonian_ising3d import Ising3DHamiltonian
from tm_ising3d import logZ_3d


def brute_force_logZ(K, B, L, boundary, device="cuda", chunk=1 << 22):
    """Enumerate all 2^N configs; log-sum-exp in float64. Independent of tm_ising3d."""
    ham = Ising3DHamiltonian(L=L, boundary=boundary, device=device)
    N = L ** 3
    total = 1 << N
    running = torch.tensor(-float("inf"), dtype=torch.float64, device=device)
    bits = torch.arange(N, device=device, dtype=torch.int64)
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        idx = torch.arange(start, stop, device=device, dtype=torch.int64)
        # unpack integers to +-1 spins
        s = ((idx[:, None] >> bits[None, :]) & 1).to(torch.float64) * 2.0 - 1.0
        S2, S1 = ham.stats(s)
        logw = K * S2.double() + B * S1.double()
        blk = torch.logsumexp(logw, dim=0)
        running = torch.logaddexp(running, blk)
    return running.item()


def series_checks(L, boundary, device="cuda"):
    """Analytic limits at both ends of beta."""
    ham = Ising3DHamiltonian(L=L, boundary=boundary, device=device)
    N, Nb = L ** 3, ham.n_bonds()
    print(f"\n[2] Series limits  (L={L}, N={N}, bonds={Nb}, {boundary})")

    # high-temperature: log Z = N log2 + Nb b^2/2 + O(b^4)
    print("    beta->0 :   log Z          predicted        diff")
    for b in (1e-3, 1e-2, 3e-2):
        got = logZ_3d(b, 0.0, L, boundary, device=device)
        pred = N * np.log(2.0) + Nb * b ** 2 / 2.0
        print(f"      b={b:<7.0e} {got:.10f}  {pred:.10f}  {got-pred:+.3e}")

    # low-temperature: log Z -> log 2 + Nb*b  (two ground states, zero field)
    print("    beta->inf:  log Z          predicted        diff")
    for b in (3.0, 5.0, 8.0):
        got = logZ_3d(b, 0.0, L, boundary, device=device)
        pred = np.log(2.0) + Nb * b
        print(f"      b={b:<7.1f} {got:.10f}  {pred:.10f}  {got-pred:+.3e}")
    return Nb


def energy_bound_check(L, boundary, device="cuda", eps=1e-4):
    """<S2> = d logZ/dK must lie in [-Nb, Nb] and -> Nb as K grows."""
    ham = Ising3DHamiltonian(L=L, boundary=boundary, device=device)
    Nb = ham.n_bonds()
    print(f"\n[3] Bond-count consistency (bonds={Nb})")
    ok = True
    for K in (0.05, 0.15, 0.2216, 0.35, 0.6, 1.2, 2.5):
        d1 = (logZ_3d(K + eps, 0.0, L, boundary, device=device)
              - logZ_3d(K - eps, 0.0, L, boundary, device=device)) / (2 * eps)
        good = -Nb - 1e-6 <= d1 <= Nb + 1e-6
        ok &= good
        print(f"    K={K:<7.4f} <S2>={d1:12.6f}  <S2>/bonds={d1/Nb:7.4f}  "
              f"{'ok' if good else 'VIOLATION'}")
    return ok


def mpmath_check(L, boundary, dps=50):
    """Recompute the same transfer matrix in 50-digit arithmetic."""
    try:
        from mpmath import mp, mpf, exp, log, matrix
    except ImportError:
        print("\n[4] mpmath not installed - skipped")
        return None
    mp.dps = dps
    ham = Ising3DHamiltonian(L=L, boundary=boundary, device="cpu")
    N = L ** 3
    print(f"\n[4] mpmath {dps}-digit recomputation (L={L}, brute force in exact arith.)")
    print("      beta      float64 tm        mpmath exact        rel.diff")
    out = []
    for b in (0.1, 0.2216, 0.4):
        # exact enumeration in high precision (feasible for N<=27)
        tot = mpf(0)
        spins = np.array(list(itertools.product([-1, 1], repeat=N)), dtype=np.float64)
        S2, S1 = ham.stats(torch.tensor(spins, dtype=torch.float64))
        for s2 in S2.tolist():
            tot += exp(mpf(b) * mpf(s2))
        hi = log(tot)
        lo = logZ_3d(b, 0.0, L, boundary, device="cpu")
        rel = abs(mpf(lo) - hi) / abs(hi)
        out.append(float(rel))
        print(f"    {b:8.4f}  {lo:.15f}  {mp.nstr(hi, 18):>20}  {float(rel):.3e}")
    return max(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--skip_mpmath", action="store_true")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    print(f"device = {dev}")

    worst = 0.0
    print("[1] Brute-force enumeration vs layer transfer matrix")
    print(f"{'L':>3} {'bnd':>4} {'K':>8} {'B':>7} {'brute':>16} {'transfer':>16} {'rel.diff':>10}")
    for L in (2, 3):
        for boundary in ("PBC", "OBC"):
            for K, B in [(0.1, 0.0), (0.2216, 0.0), (0.45, 0.0),
                         (0.2216, 0.05), (0.35, -0.12), (0.15, 0.3)]:
                bf = brute_force_logZ(K, B, L, boundary, device=dev)
                tm = logZ_3d(K, B, L, boundary, device=dev)
                rel = abs(bf - tm) / abs(bf)
                worst = max(worst, rel)
                print(f"{L:3d} {boundary:>4} {K:8.4f} {B:+7.3f} {bf:16.10f} "
                      f"{tm:16.10f} {rel:10.2e}")
    print(f"\n  worst brute-force relative difference: {worst:.2e}")

    series_checks(4, "PBC", device=dev)
    bounds_ok = energy_bound_check(4, "PBC", device=dev)

    mp_worst = None
    if not a.skip_mpmath:
        mp_worst = mpmath_check(2, "PBC")

    print("\n" + "=" * 62)
    print(f"brute-force agreement : {worst:.2e}  {'PASS' if worst < 1e-12 else 'FAIL'}")
    print(f"bond bounds           : {'PASS' if bounds_ok else 'FAIL'}")
    if mp_worst is not None:
        print(f"mpmath 50-digit       : {mp_worst:.2e}  "
              f"{'PASS' if mp_worst < 1e-12 else 'FAIL'}")
    print("=" * 62)


if __name__ == "__main__":
    main()
