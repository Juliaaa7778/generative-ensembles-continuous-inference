"""
Anchor-count ablation at FIXED TOTAL BUDGET.

Question: is the low ESS caused by having too few anchors?
Fair test: hold the TOTAL number of cached trajectories fixed and vary how many
anchors that budget is split across.  More anchors -> better coverage but fewer
samples each, so there is a genuine optimum rather than "more is always better".
"""
import os, argparse, time, numpy as np
from kcm_model import KCM1D
from kcm_large import (exact_scgf_curve, exact_chi, build_ft_doob_pool,
                       scgf_from_pool, scgf_adaptive_pool)
from select_anchors2 import select_anchors

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="FA")
ap.add_argument("--L", type=int, default=16)
ap.add_argument("--c", type=float, default=0.5)
ap.add_argument("--t", type=float, default=20.0)
ap.add_argument("--budget", type=int, default=12000, help="TOTAL trajectories")
ap.add_argument("--deltas", default="12,8,5,3.5,2.5,1.8,1.2")
ap.add_argument("--n_s", type=int, default=41)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results_ablation/anchor_ablation")
a = ap.parse_args()

os.makedirs(os.path.dirname(a.out), exist_ok=True)
kcm = KCM1D(L=a.L, model=a.model, c=a.c)
sg = np.linspace(-1.0, 1.5, a.n_s)
print(f"L={a.L} states={kcm.n} budget={a.budget}", flush=True)

t0 = time.time()
sc = np.linspace(-1.0, 1.5, 21)
chi = exact_chi(kcm, sc, a.t)
th_ex = exact_scgf_curve(kcm, sg, a.t)
scale = np.max(np.abs(th_ex))
print(f"exact reference: {time.time()-t0:.0f}s", flush=True)

rows = []
for d in [float(x) for x in a.deltas.split(",")]:
    anc = select_anchors(sc, np.abs(chi), t=a.t, delta=d)
    J = len(anc)
    n_per = max(a.budget // J, 50)
    t0 = time.time()
    pool = build_ft_doob_pool(kcm, a.t, n_per, anc, seed=a.seed)
    M = len(pool["K"])
    th_d, ess_d = scgf_from_pool(pool, sg, a.t)
    th_a, ess_a = scgf_adaptive_pool(pool, sg, a.t, seed=a.seed)
    rd = np.abs(th_d - th_ex) / scale
    ra = np.abs(th_a - th_ex) / scale
    rows.append([d, J, n_per, M, np.median(rd), rd.max(), (ess_d/M).min(),
                 (ess_d/M).mean(), np.median(ra), ra.max(), (ess_a/M).min(),
                 (ess_a/M).mean()])
    print(f"  delta={d:5.1f} J={J:2d} n_per={n_per:5d} M={M:6d} | "
          f"det med={np.median(rd):.2e} minESS/N={(ess_d/M).min():.4f} | "
          f"amis med={np.median(ra):.2e} minESS/N={(ess_a/M).min():.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

hdr = ("delta n_anchors n_per M med_det worst_det minESS_det meanESS_det "
       "med_amis worst_amis minESS_amis meanESS_amis")
np.savetxt(f"{a.out}_{a.model}_L{a.L}.txt", np.array(rows), header=hdr, fmt="%.6g")
print(f"Wrote {a.out}_{a.model}_L{a.L}.txt")
