"""
KCM SCGF demo (fixed).  CPU-only, validated against the exact tilted generator.

Changes vs run_demo.py:
  1. anchors are sampled from DOOB tilted processes, not rate-rescaled ones;
  2. the adaptive estimator performs the paper's resampling step;
  3. anchor spacing uses sqrt(t * chi), restoring the extensivity factor;
  4. bootstrap CIs and an ESS floor are reported.
"""
import os, argparse, numpy as np
from kcm_model import KCM1D
from build_trajectory_pool import build_pool
from doob_pool import build_doob_pool
from select_anchors2 import select_anchors
from estimators import (scgf_deterministic, scgf_adaptive,
                        scgf_adaptive_noresample, scgf_single_ref,
                        bootstrap_scgf)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="FA", choices=["FA", "East"])
ap.add_argument("--L", type=int, default=8)
ap.add_argument("--c", type=float, default=0.5)
ap.add_argument("--t", type=float, default=20.0)
ap.add_argument("--n_traj", type=int, default=12000, help="total trajectory budget")
ap.add_argument("--s_min", type=float, default=-1.0)
ap.add_argument("--s_max", type=float, default=1.5)
ap.add_argument("--n_s", type=int, default=51)
ap.add_argument("--delta", type=float, default=4.0)
ap.add_argument("--n_boot", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_dir", default="results_fixed")
a = ap.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
tag = f"{a.model}_L{a.L}_c{a.c}_t{a.t}"
kcm = KCM1D(L=a.L, model=a.model, c=a.c)
sg = np.linspace(a.s_min, a.s_max, a.n_s)
print(f"[{tag}] sector states = {kcm.n}")

print("exact finite-time SCGF + chi(s) ...")
th_ex, k_ex, chi_ex = kcm.activity_and_fluctuation(sg, t=a.t)
th_inf = np.array([kcm.scgf_eig(s) for s in sg])

anchors = select_anchors(sg, np.abs(chi_ex), t=a.t, delta=a.delta)
n_per = max(a.n_traj // len(anchors), 1)
print(f"{len(anchors)} anchors by sqrt(t*chi): {np.round(anchors,3)}  n_per={n_per}")

print(f"single-reference pool ({a.n_traj} traj at s_ref=0) ...")
p0 = build_pool(kcm, t_max=a.t, n_traj=a.n_traj, s_ref=0.0, seed=a.seed)
th_sr, ess_sr = scgf_single_ref(p0["K"], p0["A"], sg, t=a.t, s_ref=0.0)

print(f"Doob anchor pool ({len(anchors)} x {n_per}) ...")
pool = build_doob_pool(kcm, t_max=a.t, n_per=n_per, s_anchors=anchors, seed=a.seed)
th_det, ess_det = scgf_deterministic(pool, sg, t=a.t)
th_ad, ess_ad = scgf_adaptive(pool, sg, t=a.t, seed=a.seed)
th_bug, ess_bug = scgf_adaptive_noresample(pool, sg, t=a.t, seed=a.seed)

print(f"bootstrap ({a.n_boot} resamples) ...")
lo, hi = bootstrap_scgf(pool, sg, t=a.t, n_boot=a.n_boot, seed=a.seed)

scale = max(np.max(np.abs(th_ex)), 1e-12)
M = len(pool["K"])
hdr = ("# s theta_exact_t theta_inf theta_singleRef theta_det theta_adapt "
       "theta_noresample ci_lo ci_hi relerr_sr relerr_det relerr_ad "
       "relerr_bug ESS_sr ESS_det ESS_ad Npool_sr Npool_multi\n")
out = os.path.join(a.out_dir, f"scgf_{tag}.txt")
with open(out, "w") as f:
    f.write(hdr)
    for i, s in enumerate(sg):
        f.write(f"{s:10.5f} {th_ex[i]:14.8f} {th_inf[i]:14.8f} {th_sr[i]:14.8f} "
                f"{th_det[i]:14.8f} {th_ad[i]:14.8f} {th_bug[i]:14.8f} "
                f"{lo[i]:14.8f} {hi[i]:14.8f} "
                f"{abs(th_sr[i]-th_ex[i])/scale:12.4e} "
                f"{abs(th_det[i]-th_ex[i])/scale:12.4e} "
                f"{abs(th_ad[i]-th_ex[i])/scale:12.4e} "
                f"{abs(th_bug[i]-th_ex[i])/scale:12.4e} "
                f"{ess_sr[i]:10.2f} {ess_det[i]:10.2f} {ess_ad[i]:10.2f} "
                f"{a.n_traj:8d} {M:8d}\n")
np.savetxt(os.path.join(a.out_dir, f"anchors_{tag}.txt"), anchors, fmt="%.5f")

r = lambda x: np.abs(x - th_ex) / scale
print(f"\nmedian rel.err  single-ref {np.median(r(th_sr)):.3e} | "
      f"det {np.median(r(th_det)):.3e} | adaptive {np.median(r(th_ad)):.3e} | "
      f"no-resample(buggy) {np.median(r(th_bug)):.3e}")
print(f"worst  rel.err  single-ref {r(th_sr).max():.3e} | "
      f"det {r(th_det).max():.3e} | adaptive {r(th_ad).max():.3e}")
print(f"min ESS/N       single-ref {(ess_sr/a.n_traj).min():.4f} | "
      f"det {(ess_det/M).min():.4f} | adaptive {(ess_ad/M).min():.4f}")
print(f"Wrote {out}")
