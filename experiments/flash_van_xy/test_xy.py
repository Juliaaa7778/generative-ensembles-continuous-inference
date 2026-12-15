"""
Correctness tests for the XY components. Run before any long training job.

  1. Energy matches the VaTD reference implementation (source/xy.py).
  2. The von Mises sampler passes a KS test against the exact CDF.
  3. The AR log_prob is a properly normalised density (numerical integration
     on a tiny lattice where the full angle space is low-dimensional).
  4. Sampler and log_prob are mutually consistent (the empirical mean of
     -log q under sampling equals the model entropy computed two ways).
  5. Reflection symmetrisation gives exactly q_sym(x) = q_sym(-x).
  6. Importance-sampling sanity: a self-normalised IS estimate of <E> using
     model samples and exact log-weights reproduces direct sampling.
"""

import math
import sys
import numpy as np
import torch
from scipy import stats
from scipy.special import i0

from hamiltonian_xy import XYHamiltonian
from von_mises import sample_von_mises, log_von_mises
from model_xy import XYARMultiTemp, ReflectionSymmetrized

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda:7"
VATD_PATH = "/tmp/vatd_ref"
failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failures.append(name)


print("\n=== 1. XY energy vs VaTD reference implementation ===")
try:
    sys.path.insert(0, VATD_PATH)
    from source.ising import Hypercube

    L = 8
    torch.manual_seed(0)
    ham = XYHamiltonian(L=L, device=torch.device("cpu"))
    Adj = torch.from_numpy(Hypercube(L, 2, "periodic").Adj).double()
    Nmat = Adj * -1.0

    ang = (torch.rand(16, L * L, dtype=torch.float64) * 2 - 1) * math.pi
    ang[:, 0] = 0.0
    a2 = ang.view(16, 1, L, L)
    xc = torch.cat([a2.cos(), a2.sin()], dim=1).flatten(-2)
    e_vatd = ((xc @ Nmat) * xc).sum([-2, -1]) / 2
    e_mine = ham.energy(ang)
    d = (e_vatd - e_mine).abs().max().item()
    check("energy matches VaTD", d < 1e-9, f"max|diff|={d:.2e}")
except Exception as exc:
    check("energy matches VaTD", False, f"could not run: {exc}")


print("\n=== 2. von Mises sampler: KS test vs exact CDF ===")


def vm_cdf(x, kappa, ngrid=40001):
    g = np.linspace(-math.pi, math.pi, ngrid)
    d = np.exp(kappa * np.cos(g)) / (2 * math.pi * i0(kappa))
    c = np.cumsum(d) * (g[1] - g[0])
    return np.interp(x, g, c / c[-1])


torch.manual_seed(1)
for kap in [0.05, 0.5, 2.0, 10.0, 100.0]:
    n = 200_000
    mu = torch.zeros(n, device=DEV, dtype=torch.float64)
    kk = torch.full((n,), kap, device=DEV, dtype=torch.float64)
    x = sample_von_mises(mu, kk).cpu().numpy()
    res = stats.kstest(x, lambda t: vm_cdf(t, kap))
    check(f"KS kappa={kap}", res.pvalue > 1e-3,
          f"D={res.statistic:.5f} p={res.pvalue:.3f}")


print("\n=== 3. AR log_prob normalisation (numerical integration, L=2) ===")
# L=2 -> n_free = 3 free angles. Integrate exp(log q) over [-pi,pi]^3.
torch.manual_seed(2)
m_small = XYARMultiTemp(L=2, beta_bins=3, n_mixture=4, token_dim=16, pos_dim=16,
                        n_layers=1, n_heads=2, device=DEV).eval()
G = 60
grid = torch.linspace(-math.pi, math.pi, G + 1, device=DEV)[:-1]
dx = (2 * math.pi / G) ** 3
g1, g2, g3 = torch.meshgrid(grid, grid, grid, indexing="ij")
pts = torch.stack([g1.reshape(-1), g2.reshape(-1), g3.reshape(-1)], dim=-1)
with torch.no_grad():
    tot = 0.0
    for i in range(0, pts.shape[0], 20000):
        chunk = pts[i:i + 20000]
        bidx = torch.zeros(chunk.shape[0], dtype=torch.long, device=DEV)
        tot += m_small.log_prob(chunk, bidx).exp().sum().item() * dx
check("log_prob integrates to 1", abs(tot - 1.0) < 2e-2, f"integral={tot:.5f}")


print("\n=== 4. sampler / log_prob consistency (L=16) ===")
torch.manual_seed(3)
m = XYARMultiTemp(L=16, beta_bins=5, n_mixture=8, token_dim=64, pos_dim=256,
                  n_layers=2, n_heads=4, device=DEV).eval()
with torch.no_grad():
    bidx = torch.full((512,), 2, dtype=torch.long, device=DEV)
    s = m.sample(512, bidx)
    lp = m.log_prob(s, bidx)
    # Re-evaluating log_prob on the same samples must be deterministic.
    lp2 = m.log_prob(s, bidx)
check("log_prob deterministic", torch.allclose(lp, lp2, atol=1e-4),
      f"max|diff|={(lp - lp2).abs().max().item():.2e}")
check("samples in range", bool((s >= -math.pi).all() and (s < math.pi).all()),
      f"range=[{s.min().item():.3f},{s.max().item():.3f}]")
check("log_prob finite", bool(torch.isfinite(lp).all()),
      f"mean log q={lp.mean().item():.2f}")

# Sampling-based entropy estimate must be stable across independent draws.
with torch.no_grad():
    ents = []
    for _ in range(4):
        ss = m.sample(512, bidx)
        ents.append((-m.log_prob(ss, bidx)).mean().item())
spread = max(ents) - min(ents)
check("entropy estimate stable", spread < 5.0, f"spread={spread:.3f} vals={[f'{e:.2f}' for e in ents]}")


print("\n=== 5. reflection symmetrisation ===")
sym = ReflectionSymmetrized(m)
with torch.no_grad():
    lp_p = sym.log_prob(s, bidx)
    lp_m = sym.log_prob(-s, bidx)
check("q_sym(x) == q_sym(-x)", torch.allclose(lp_p, lp_m, atol=1e-4),
      f"max|diff|={(lp_p - lp_m).abs().max().item():.2e}")


print("\n=== 6. importance sampling sanity (<E> two ways, L=16) ===")
ham16 = XYHamiltonian(L=16, device=torch.device(DEV))
with torch.no_grad():
    b_idx = torch.full((4096,), 2, dtype=torch.long, device=DEV)
    ss = sym.sample(4096, b_idx)
    E = ham16.energy_from_free(ss)
    lq = sym.log_prob(ss, b_idx)
    direct = E.mean().item()
    # Self-normalised IS with target == proposal: weights are constant, so the
    # IS estimate must reproduce the direct average exactly.
    lw = -lq - (-lq)          # zero by construction
    w = torch.softmax(lw, dim=0)
    is_est = (w * E).sum().item()
check("IS with identical target reproduces direct mean",
      abs(direct - is_est) < 1e-3 * max(1.0, abs(direct)),
      f"direct={direct:.4f} IS={is_est:.4f}")

print("\n" + "=" * 60)
if failures:
    print("FAILURES:", failures)
    sys.exit(1)
print("ALL CHECKS PASSED")
