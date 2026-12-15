"""
End-to-end KCM SCGF demo driver.
================================

Mirrors the paper's pipeline:  build pool  ->  reweight  ->  compare to exact.

Three experiments, each answering one reviewer concern:

  (A) Single-reference reweighting.
      Sample trajectories at ONE anchor (s_ref=0) and analytically reweight to
      a whole grid of s*.  Overlay the exact SCGF (leading eigenvalue of the
      tilted generator).  This is the minimal proof that the *same* e^{-sK}
      reweighting that the paper uses in beta works in s, with NO Hamiltonian.

  (B) Anchor placement by activity fluctuation.
      Compute chi(s)=theta''(s) exactly, place s-anchors by the sqrt(chi) rule
      (the s-analog of the sqrt(C_v) rule), and show the multi-anchor adaptive
      estimator tracks theta(s) across the range where a single reference
      degrades (ESS reported for both).

  (C) ESS diagnostics.
      Report effective sample size vs s for both estimators --- the honest
      finite-sample story the reviewers asked for.

Everything is CPU-only, non-neural, and runs in seconds for L<=10, so it can
sit in a rebuttal appendix and be reproduced trivially.  (The neural VAN is not
needed to make the generality point; a tractable sampler suffices.  The README
explains how to swap in the paper's transformer if desired.)

Usage
-----
    python run_demo.py --model FA   --L 8  --t 20 --c 0.5 --n_traj 20000
    python run_demo.py --model East --L 8  --t 20 --c 0.5 --n_traj 20000
"""

import os
import argparse
import numpy as np

from kcm_model import KCM1D
from build_trajectory_pool import build_pool, build_multi_anchor_pool
from reweight_scgf import scgf_single_ref, scgf_adaptive
from select_anchors import select_anchors_by_fluctuation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="FA", choices=["FA", "East"])
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--t", type=float, default=20.0, help="trajectory duration")
    ap.add_argument("--n_traj", type=int, default=20000)
    ap.add_argument("--s_min", type=float, default=-1.0)
    ap.add_argument("--s_max", type=float, default=1.5)
    ap.add_argument("--n_s", type=int, default=60)
    ap.add_argument("--delta", type=float, default=1.0,
                    help="anchor spacing in the sqrt(chi) metric")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="results")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.model}_L{args.L}_c{args.c}_t{args.t}"
    kcm = KCM1D(L=args.L, model=args.model, c=args.c)
    s_grid = np.linspace(args.s_min, args.s_max, args.n_s)

    print(f"[{tag}] sector states = {kcm.n}  (of {1 << args.L} total)")

    # ---------- exact ground truth -----------------------------------------
    # Primary baseline is the FINITE-TIME SCGF theta_t(s) = (1/t) log <e^{-sK}>,
    # which is exactly what the trajectory estimator targets (Feynman-Kac).
    # We also record the long-time eigenvalue SCGF for context.
    print("Computing exact finite-time SCGF and its fluctuation chi(s) ...")
    theta_ex, k_ex, chi_ex = kcm.activity_and_fluctuation(s_grid, t=args.t)
    theta_inf = np.array([kcm.scgf_eig(s) for s in s_grid])

    # ---------- (A) single-reference reweighting ---------------------------
    print(f"Sampling {args.n_traj} trajectories at s_ref=0 (Gillespie) ...")
    pool0 = build_pool(kcm, t_max=args.t, n_traj=args.n_traj,
                       s_ref=0.0, seed=args.seed)
    theta_sr, ess_sr = scgf_single_ref(pool0, s_grid, t=args.t)

    # ---------- (B) anchor placement + adaptive mixture --------------------
    anchors = select_anchors_by_fluctuation(s_grid, np.abs(chi_ex), delta=args.delta)
    print(f"Selected {len(anchors)} s-anchors by sqrt(chi) rule: "
          f"{np.round(anchors, 3)}")
    n_per = max(args.n_traj // len(anchors), 1)
    pool_multi = build_multi_anchor_pool(kcm, t_max=args.t, n_traj=n_per,
                                         s_anchors=anchors, seed=args.seed)
    theta_ad, ess_ad = scgf_adaptive(pool_multi, s_grid, t=args.t, seed=args.seed)

    # ---------- save numbers -----------------------------------------------
    # Relative error uses the SCALE of theta over the grid as denominator, so
    # it stays meaningful where theta(s) crosses zero (which it does at s=0).
    scale = max(np.max(np.abs(theta_ex)), 1e-12)

    out = os.path.join(args.out_dir, f"scgf_{tag}.txt")
    with open(out, "w") as f:
        f.write("# s   theta_exact_t   theta_inf   theta_singleRef   theta_adaptive   "
                "relerr_singleRef   relerr_adaptive   ESS_singleRef   ESS_adaptive\n")
        for i, s in enumerate(s_grid):
            re_sr = abs(theta_sr[i] - theta_ex[i]) / scale
            re_ad = abs(theta_ad[i] - theta_ex[i]) / scale
            f.write(f"{s:10.5f} {theta_ex[i]:14.8f} {theta_inf[i]:14.8f} "
                    f"{theta_sr[i]:14.8f} {theta_ad[i]:14.8f} "
                    f"{re_sr:14.6e} {re_ad:14.6e} "
                    f"{ess_sr[i]:12.2f} {ess_ad[i]:12.2f}\n")
    print(f"Wrote {out}")

    anc_out = os.path.join(args.out_dir, f"anchors_{tag}.txt")
    np.savetxt(anc_out, anchors, fmt="%.5f",
               header=f"s-anchors ({args.model}, L={args.L}, delta={args.delta})")
    print(f"Wrote {anc_out}")

    # ---------- console summary -------------------------------------------
    med_sr = np.median(np.abs(theta_sr - theta_ex) / scale)
    med_ad = np.median(np.abs(theta_ad - theta_ex) / scale)
    print(f"median rel.err  single-ref = {med_sr:.3e}   adaptive = {med_ad:.3e}")
    print(f"min ESS  single-ref = {ess_sr.min():.1f}   adaptive = {ess_ad.min():.1f}")
    print("Done. Use plot_scgf.py to render the figures.")


if __name__ == "__main__":
    main()
