#!/usr/bin/env python3
"""
Diagnose the reported 'large relative error' of the XY run.

Separates three quantities that the current rebuttal text mixes together:

  1. statistical error of the MH-AMIS logZ estimator (bootstrap),
  2. variational-bound gap at the anchors (= KL/beta, the trainable part),
  3. error of the *reference* it is compared against (MCMC + trapezoid TI,
     then linearly interpolated onto the target grid).

If (3) dominates, the reported deviation measures the reference, not the method.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid

N = 256
OUT = "out/xy_L16_main"

cont = np.loadtxt(f"{OUT}/amis_continuous.txt")
keys = "beta f logZ_per_site rel_std f_std ess_frac E_per_site Cv_per_site m2 f_boot_lo f_boot_hi f_boot_std".split()
C = {k: cont[:, i] for i, k in enumerate(keys)}
anc = np.loadtxt(f"{OUT}/amis_at_anchors.txt")          # beta f rel_std ess_frac
vfe = np.loadtxt(f"{OUT}/XY_L16_PBC_seed11_vfe.txt")     # beta F STD relSTD
ti = np.loadtxt("out/xy_L16_ti_reference.txt")           # beta E logZ logZ/N f
sig = np.loadtxt("out/xy_L16_sigmaE.txt")                # beta sigma_E E E/N err_E Cv m2

beta, f_amis = C["beta"], C["f"]
logZ_amis = -f_amis * beta * N

print("=" * 72)
print("1) statistical error of MH-AMIS itself (bootstrap over the pool)")
rel_stat = C["f_boot_std"] / np.abs(f_amis)
print(f"   relative f: median {np.median(rel_stat):.2e}  max {rel_stat.max():.2e}")

print()
print("2) variational gap at the anchors:  F_var - F_amis  (must be >= 0)")
gap = vfe[:, 1] - anc[:, 1]
rel_gap = gap / np.abs(vfe[:, 1])
print(f"   absolute F/N gap: min {gap.min():+.2e}  max {gap.max():+.2e}")
print(f"   relative        : median {np.median(rel_gap):.2e}  max {rel_gap.max():.2e}")
print(f"   negative gaps (bound violated): {(gap < 0).sum()} / {gap.size}")
# predicted gap from the per-sample spread: KL ~ Var(beta E + log q)/2
pred = (vfe[:, 0] * N * vfe[:, 2]) ** 2 / 2 / (vfe[:, 0] * N)
print(f"   predicted from STD (KL/2 model): median {np.median(pred):.2e} "
      f"vs measured {np.median(gap):.2e}")

print()
print("=" * 72)
print("3) error of the TI reference")
b_ti, E_ti, logZ_ti = ti[:, 0], ti[:, 1], ti[:, 2]
h = b_ti[1] - b_ti[0]
print(f"   TI grid: {b_ti.size} points, h = {h:.4f}")

# (a) quadrature error: Richardson between h and 2h trapezoid
logZ0 = (N - 1) * math.log(2 * math.pi)
lz_h = logZ0 - cumulative_trapezoid(E_ti, b_ti, initial=0.0)
lz_2h = logZ0 - cumulative_trapezoid(E_ti[::2], b_ti[::2], initial=0.0)
quad_err = np.abs(lz_h[::2] - lz_2h) / 3.0        # trapezoid is O(h^2)
f_h = np.where(b_ti[::2] > 0, -lz_h[::2] / np.maximum(b_ti[::2], 1e-30) / N, np.nan)
rel_quad = quad_err / np.maximum(np.abs(lz_h[::2]), 1e-30)
rel_quad_f = quad_err / np.maximum(b_ti[::2], 1e-30) / N / np.abs(f_h)
print(f"   (a) quadrature (Richardson) on logZ : median {np.nanmedian(rel_quad):.2e}"
      f"  max {np.nanmax(rel_quad):.2e}")
print(f"       same expressed as relative f     : median {np.nanmedian(rel_quad_f):.2e}"
      f"  max {np.nanmax(rel_quad_f):.2e}")

# (b) MCMC error on <E> propagated through the integral
err_E = np.interp(b_ti, sig[:, 0], sig[:, 4], left=sig[0, 4], right=sig[-1, 4])
mc_err = np.sqrt(cumulative_trapezoid((err_E * h) ** 2, initial=0.0)[-1]) if False else None
mc_lz = np.cumsum(np.abs(err_E) * h)              # worst-case coherent accumulation
rel_mc_f = mc_lz / np.maximum(b_ti, 1e-30) / N / np.abs(np.nan_to_num(ti[:, 4], nan=1))
print(f"   (b) MCMC noise on <E>, worst-case coherent: relative f up to "
      f"{np.nanmax(rel_mc_f[b_ti > 0.4]):.2e}")

# (c) interpolation error of the reference onto the target grid
f_ti_lin = np.interp(beta, b_ti[1:], ti[1:, 4])           # what amis_xy.py does
cs_logZ = CubicSpline(b_ti, logZ_ti)
f_ti_spline = -cs_logZ(beta) / (beta * N)
interp_err = np.abs((f_ti_lin - f_ti_spline) / f_ti_spline)
print(f"   (c) linear-interp-of-f vs spline-of-logZ: median {np.median(interp_err):.2e}"
      f"  max {interp_err.max():.2e}")

print()
print("=" * 72)
print("4) AMIS vs TI, the two ways of comparing")
dev_lin = np.abs((f_amis - f_ti_lin) / f_ti_lin)
dev_spl = np.abs((f_amis - f_ti_spline) / f_ti_spline)
for name, d in (("as reported (linear interp of f)", dev_lin),
                ("spline on logZ instead", dev_spl)):
    print(f"   {name:34s} median {np.median(d):.2e}  max {d.max():.2e}"
          f"  @beta={beta[d.argmax()]:.3f}")

print()
print("=" * 72)
print("5) internal consistency that needs no reference:")
print("   thermodynamic identity  dlogZ/dbeta = -<E>")
cs = CubicSpline(beta, logZ_amis)
E_from_slope = -cs(beta, 1)
E_amis = C["E_per_site"] * N
E_mcmc = np.interp(beta, sig[:, 0], sig[:, 2])
r1 = np.abs((E_from_slope - E_amis) / E_amis)
r2 = np.abs((E_amis - E_mcmc) / E_mcmc)
print(f"   d logZ/dbeta vs AMIS <E> : median {np.median(r1):.2e}  max {r1.max():.2e}")
print(f"   AMIS <E>     vs MCMC <E> : median {np.median(r2):.2e}  max {r2.max():.2e}")

print()
print("   AMIS at anchors vs the same anchor's variational F (already in 2)")
print("   -> the only sub-1e-5 comparisons available are internal ones;")
print("      the TI table cannot resolve better than ~1e-4.")
