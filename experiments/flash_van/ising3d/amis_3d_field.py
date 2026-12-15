"""
MH-AMIS reconstruction on the 2D parameter family (beta, B) of the 3D Ising model.

amis_3d.main() hard-codes B_star = 0. The pool builder and the estimator in that
module already carry the field through, so this driver only replaces the target
sweep: a (beta x B) grid instead of a beta line. Everything else is imported.
"""

import argparse
import json
import os

import numpy as np
import torch

from amis_3d import build_pool, amis_estimate, bootstrap
from hamiltonian_ising3d import Ising3DHamiltonian
from model_ising3d import Ising3DFlashARModelPatch
from tm_ising3d import logZ_3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--n_per_anchor", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--n_mcmc", type=int, default=92000)
    ap.add_argument("--n_beta", type=int, default=25)
    ap.add_argument("--n_field", type=int, default=21)
    ap.add_argument("--beta_min", type=float, default=0.15)
    ap.add_argument("--beta_max", type=float, default=0.40)
    ap.add_argument("--field_min", type=float, default=-0.10)
    ap.add_argument("--field_max", type=float, default=0.10)
    ap.add_argument("--n_boot", type=int, default=60,
                    help="fewer replicates than the 1D sweep: 525 targets here")
    ap.add_argument("--n_mcmc_boot", type=int, default=20000)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the completed columns in --out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()

    device = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    ta = argparse.Namespace(**ck["args"])
    K_np, B_np = ck["K"], ck["B"]
    rng = np.random.default_rng(a.seed)

    ham = Ising3DHamiltonian(ta.L, device, ta.boundary)
    N = ham.n
    model = Ising3DFlashARModelPatch(
        L=ta.L, beta_bins=len(K_np), M=2, patch_size=ta.patch_size,
        token_dim=ta.token_dim, pos_dim=ta.pos_dim, n_layers=ta.n_layers,
        n_heads=ta.n_heads, device=a.device).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    print(f"building pool: {len(K_np)} anchors x {a.n_per_anchor} "
          f"(z2={ta.z2})", flush=True)
    pool = build_pool(model, ham, K_np, B_np, a.n_per_anchor, a.batch,
                      ta.z2, ta.L, ta.patch_size, device)

    betas = np.linspace(a.beta_min, a.beta_max, a.n_beta)
    fields = np.linspace(a.field_min, a.field_max, a.n_field)

    def dump(rows_so_far, done_cols):
        """Write partial results after every beta column.

        The sweep is long enough that losing it to a disconnect is a real cost, so
        the file is rewritten each column and carries how many columns are valid.
        """
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        tmp = a.out + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(L=ta.L, boundary=ta.boundary, N=N,
                           anchors_K=K_np.tolist(), anchors_B=B_np.tolist(),
                           betas=betas.tolist(), fields=fields.tolist(),
                           n_per_anchor=a.n_per_anchor, n_mcmc=a.n_mcmc,
                           n_boot=a.n_boot, n_mcmc_boot=a.n_mcmc_boot,
                           ci_level=0.95, seed=a.seed,
                           n_beta_done=done_cols, complete=done_cols == a.n_beta,
                           rows=rows_so_far), fh, indent=2)
        os.replace(tmp, a.out)   # atomic: a reader never sees a half-written file

    rows = []
    start_col = 0
    if a.resume and os.path.exists(a.out):
        prev = json.load(open(a.out))
        if (prev.get("betas") == betas.tolist()
                and prev.get("fields") == fields.tolist()
                and prev.get("n_boot") == a.n_boot):
            start_col = prev.get("n_beta_done", 0)
            rows = prev["rows"][:start_col * a.n_field]
            print(f"resuming after {start_col}/{a.n_beta} completed columns",
                  flush=True)
        else:
            print("existing file has a different grid; starting over", flush=True)

    print(f"\nsweeping {a.n_beta} x {a.n_field} = {a.n_beta * a.n_field} targets",
          flush=True)
    for bi, b in enumerate(betas):
        if bi < start_col:
            continue
        for B in fields:
            ex = logZ_3d(float(b), float(B), ta.L, ta.boundary, device=a.device)
            f_ex = -ex / (b * N)
            r_mh = amis_estimate(pool, float(b), float(B), a.n_mcmc, rng, True)
            r_un = amis_estimate(pool, float(b), float(B), a.n_mcmc, rng, False)
            f_mh = -r_mh["logZ"] / (b * N)
            f_un = -r_un["logZ"] / (b * N)
            rows.append(dict(
                beta=float(b), B=float(B), f_exact=f_ex, f_mh=f_mh, f_uni=f_un,
                relerr_mh=abs(f_mh - f_ex) / abs(f_ex),
                relerr_uni=abs(f_un - f_ex) / abs(f_ex),
                ess_mh=r_mh["ess"], ess_uni=r_un["ess"],
                m_mh=r_mh["m_per_site"] / N,
                Cv_mh=b ** 2 * r_mh["Cv_num"] / N))
            if a.n_boot > 0:
                ci = bootstrap(pool, float(b), float(B), a.n_mcmc_boot,
                               rng, True, a.n_boot)
                rows[-1].update(
                    f_mh_lo=-ci["logZ"][1] / (b * N),
                    f_mh_hi=-ci["logZ"][0] / (b * N),
                    m_mh_lo=ci["m_per_site"][0] / N,
                    m_mh_hi=ci["m_per_site"][1] / N,
                    ess_mh_lo=ci["ess"][0], ess_mh_hi=ci["ess"][1])
        em = np.array([r["relerr_mh"] for r in rows])
        dump(rows, bi + 1)
        print(f"  beta={b:.4f} done ({bi + 1}/{a.n_beta})  "
              f"running median rel.err {np.median(em):.2e}", flush=True)

    dump(rows, a.n_beta)

    em = np.array([r["relerr_mh"] for r in rows])
    eu = np.array([r["relerr_uni"] for r in rows])
    print(f"\nMH-AMIS  median {np.median(em):.3e}  max {em.max():.3e}")
    print(f"Uniform  median {np.median(eu):.3e}  max {eu.max():.3e}")
    print(f"ESS/N    MH {np.mean([r['ess_mh'] for r in rows]):.3f}  "
          f"uni {np.mean([r['ess_uni'] for r in rows]):.3f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
