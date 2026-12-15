"""L=16 KCM SCGF run (CPU, sparse exact reference + finite-time Doob anchors)."""
import os, argparse, time, numpy as np
from kcm_model import KCM1D
from kcm_large import (exact_scgf_curve, exact_chi, build_ft_doob_pool,
                       scgf_from_pool, scgf_adaptive_pool, bootstrap_pool,
                       sparse_tilted_generator)
from scipy.sparse.linalg import eigs
from select_anchors2 import select_anchors

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="FA", choices=["FA", "East"])
ap.add_argument("--L", type=int, default=16)
ap.add_argument("--c", type=float, default=0.5)
ap.add_argument("--t", type=float, default=20.0)
ap.add_argument("--n_per", type=int, default=1500)
ap.add_argument("--s_min", type=float, default=-1.0)
ap.add_argument("--s_max", type=float, default=1.5)
ap.add_argument("--n_s", type=int, default=41)
ap.add_argument("--n_chi", type=int, default=21)
ap.add_argument("--delta", type=float, default=4.0)
ap.add_argument("--n_boot", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_dir", default="results_L16")
a = ap.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
tag = f"{a.model}_L{a.L}_c{a.c}_t{a.t}"
T0 = time.time()
kcm = KCM1D(L=a.L, model=a.model, c=a.c)
print(f"[{tag}] sector states = {kcm.n}  ({time.time()-T0:.1f}s)", flush=True)

sg = np.linspace(a.s_min, a.s_max, a.n_s)

t0 = time.time()
sc_grid = np.linspace(a.s_min, a.s_max, a.n_chi)
chi = exact_chi(kcm, sc_grid, a.t)
anchors = select_anchors(sc_grid, np.abs(chi), t=a.t, delta=a.delta)
print(f"chi + anchors ({time.time()-t0:.1f}s): {len(anchors)} anchors "
      f"{np.round(anchors,3)}", flush=True)

t0 = time.time()
th_ex = exact_scgf_curve(kcm, sg, a.t, verbose=True)
print(f"exact theta_t ({a.n_s} pts): {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
th_inf = np.empty(a.n_s)
for i, s in enumerate(sg):
    W = sparse_tilted_generator(kcm, s)
    w = eigs(W.tocsc(), k=1, which="LR", maxiter=100000, tol=1e-11,
             return_eigenvectors=False)
    th_inf[i] = float(w.real.max())
print(f"exact theta_inf: {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
pool = build_ft_doob_pool(kcm, a.t, a.n_per, anchors, seed=a.seed, verbose=True)
M = len(pool["K"])
print(f"pool ({len(anchors)}x{a.n_per}={M}): {time.time()-t0:.1f}s", flush=True)

th_det, ess_det = scgf_from_pool(pool, sg, a.t)
th_ad, ess_ad = scgf_adaptive_pool(pool, sg, a.t, seed=a.seed)
J = len(anchors)
th_uni, ess_uni = scgf_from_pool(pool, sg, a.t,
                                 log_alpha=np.full(J, -np.log(J)))

# single reference: the s=0 finite-time Doob is the bare dynamics itself
t0 = time.time()
pool0 = build_ft_doob_pool(kcm, a.t, M, [0.0], seed=a.seed + 77)
th_sr, ess_sr = scgf_from_pool(pool0, sg, a.t)
print(f"single-ref pool ({M}): {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
lo, hi = bootstrap_pool(pool, sg, a.t, n_boot=a.n_boot, seed=a.seed)
print(f"bootstrap: {time.time()-t0:.1f}s", flush=True)

scale = max(np.max(np.abs(th_ex)), 1e-12)
out = os.path.join(a.out_dir, f"scgf_{tag}.txt")
with open(out, "w") as f:
    f.write("# s theta_exact_t theta_inf theta_singleRef theta_det theta_adapt "
            "theta_uniform ci_lo ci_hi relerr_sr relerr_det relerr_ad "
            "relerr_uni ESS_sr ESS_det ESS_ad ESS_uni Npool_sr Npool_multi\n")
    for i, s in enumerate(sg):
        f.write(f"{s:10.5f} {th_ex[i]:16.10f} {th_inf[i]:16.10f} {th_sr[i]:16.10f} "
                f"{th_det[i]:16.10f} {th_ad[i]:16.10f} {th_uni[i]:16.10f} "
                f"{lo[i]:16.10f} {hi[i]:16.10f} "
                f"{abs(th_sr[i]-th_ex[i])/scale:12.4e} "
                f"{abs(th_det[i]-th_ex[i])/scale:12.4e} "
                f"{abs(th_ad[i]-th_ex[i])/scale:12.4e} "
                f"{abs(th_uni[i]-th_ex[i])/scale:12.4e} "
                f"{ess_sr[i]:10.2f} {ess_det[i]:10.2f} {ess_ad[i]:10.2f} "
                f"{ess_uni[i]:10.2f} {M:8d} {M:8d}\n")
np.savetxt(os.path.join(a.out_dir, f"anchors_{tag}.txt"), anchors, fmt="%.5f")

r = lambda x: np.abs(x - th_ex) / scale
print(f"\n=== {tag} (total {time.time()-T0:.0f}s) ===")
for nm, th, es in (("single-ref", th_sr, ess_sr), ("uniform mix", th_uni, ess_uni),
                   ("determ. mix", th_det, ess_det), ("MH-AMIS", th_ad, ess_ad)):
    print(f"{nm:12s} median {np.median(r(th)):.3e}  worst {r(th).max():.3e}  "
          f"minESS/N {(es/M).min():.4f}")
print(f"Wrote {out}")
