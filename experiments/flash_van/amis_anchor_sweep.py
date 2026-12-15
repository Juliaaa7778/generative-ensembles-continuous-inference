#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
amis_anchor_sweep.py
====================
Anchor-density sweep for MH-AMIS, to be compared head-to-head with the
interpolation baseline of `interp_baseline.py` at MATCHED anchor count K.

Motivation (NeurIPS rebuttal, Reviewer PERr):

    "a natural baseline would be to train discrete models at *some* discrete
     temperatures and directly ensemble or interpolate them for uncovered
     target temperatures"

`interp_baseline.py` already sweeps K in {8,16,23,35,69} for the *interpolation*
baseline.  This script produces the corresponding MH-AMIS numbers so the two can
be reported at the same K, instead of comparing K=8 interpolation against K=69
MH-AMIS (which is not an apples-to-apples comparison).

No retraining is involved.  The K=69 anchors were trained jointly by a single
shared Transformer; a K-anchor subset is obtained by *masking* the cached pool
down to the samples/log-probabilities of the selected anchors.  Because the
anchors were placed at uniform cumulative thermodynamic distance (ds = 1.0),
picking every ~69/K-th index reproduces the anchor locations that the same
placement rule would yield at the coarser spacing ds ~ 69/K, including its
densification around beta_c.

Two sample-budget protocols are supported:

  --protocol fixed_per_anchor   keep S samples per anchor (pool shrinks to K*S).
                                Corresponds to "train K anchors with the same
                                per-anchor sample count".
  --protocol matched_total      upsample each retained anchor so the total pool
                                size stays at 69*S.  More generous to the small-K
                                setting and matches total sampling budget.

Outputs (in --out_dir):
  amis_anchor_sweep.txt          per-K summary statistics
  amis_anchor_sweep_K<K>.txt     per-target-beta curves for each K
"""
from pathlib import Path as _PortablePath  # repository-relative execution

import os
import argparse
import numpy as np
from scipy.special import logsumexp

BETA_C = 0.44069


def window_stats(beta, err, lo=0.40, hi=0.48):
    """(median, mean, max) globally and inside a near-critical window."""
    beta = np.asarray(beta)
    err = np.asarray(err)
    g = (np.median(err), np.mean(err), np.max(err))
    m = (beta > lo) & (beta < hi)
    if m.sum() == 0:
        w = (np.nan, np.nan, np.nan)
    else:
        w = (np.median(err[m]), np.mean(err[m]), np.max(err[m]))
    return g, w


def load_pool(path):
    d = np.load(path, allow_pickle=True)
    return {
        "energies": np.asarray(d["energies"], dtype=np.float64),
        "log_probs_matrix": np.asarray(d["log_probs_matrix"], dtype=np.float64),
        "betas": np.asarray(d["betas"], dtype=np.float64),
    }


def subset_pool(pool, keep_idx, protocol, rng):
    """
    Restrict the cached pool to the anchors in `keep_idx`.

    The pool is laid out as K contiguous blocks of `samples_per_beta` samples,
    block k holding the samples drawn from anchor k (same convention as
    free_energy_surface.build_reweighted_pool).
    """
    E = pool["energies"]
    LP = pool["log_probs_matrix"]
    K_full = LP.shape[1]
    S = len(E) // K_full

    if protocol == "matched_total":
        n_draw = int(round(K_full * S / len(keep_idx)))
    else:
        n_draw = S

    e_parts, lp_parts = [], []
    for k in keep_idx:
        start = k * S
        replace = n_draw > S
        chosen = rng.choice(S, size=n_draw, replace=replace)
        idx = start + chosen
        e_parts.append(E[idx])
        lp_parts.append(LP[np.ix_(idx, keep_idx)])

    return {
        "energies": np.concatenate(e_parts, axis=0),
        "log_probs_matrix": np.concatenate(lp_parts, axis=0),
        "betas": pool["betas"][keep_idx],
        "samples_per_anchor": n_draw,
    }


def compute_mcmc_alpha(pool, target_beta, n_mcmc_steps, rng):
    """
    Independent-proposal MH on the pool to estimate alpha_k(beta) = N_acc_k/N_total.
    Mirrors free_energy_surface.compute_mcmc_alpha, with an explicit RNG.
    """
    E = pool["energies"]
    LP = pool["log_probs_matrix"]
    K = LP.shape[1]
    N_pool = len(E)
    S = N_pool // K

    log_q_mix = logsumexp(LP - np.log(K), axis=1)
    log_w = -target_beta * E - log_q_mix

    current = rng.integers(N_pool)
    log_rand = np.log(rng.random(n_mcmc_steps))
    proposals = rng.integers(0, N_pool, size=n_mcmc_steps)
    recorded = np.empty(n_mcmc_steps, dtype=np.int64)

    for i in range(n_mcmc_steps):
        prop = proposals[i]
        ratio = log_w[prop] - log_w[current]
        if ratio >= 0 or log_rand[i] < ratio:
            current = prop
        recorded[i] = current

    k_labels = np.clip(recorded // S, 0, K - 1)
    N_acc_k = np.bincount(k_labels, minlength=K)
    return N_acc_k / n_mcmc_steps, N_acc_k


def build_reweighted_pool(pool, N_acc_k, rng):
    """Draw N_acc_k[k] samples from anchor block k; concatenate."""
    E = pool["energies"]
    LP = pool["log_probs_matrix"]
    K = LP.shape[1]
    S = len(E) // K

    e_parts, lp_parts = [], []
    for k in range(K):
        n_draw = int(N_acc_k[k])
        if n_draw == 0:
            continue
        start = k * S
        replace = n_draw > S
        chosen = rng.choice(S, size=n_draw, replace=replace)
        idx = start + chosen
        e_parts.append(E[idx])
        lp_parts.append(LP[idx])

    return {
        "energies": np.concatenate(e_parts, axis=0),
        "log_probs_matrix": np.concatenate(lp_parts, axis=0),
    }


def free_energy_mhamis(pool, target_betas, L, n_mcmc_steps, rng):
    """MH-AMIS free energy density f(beta) on the given target grid."""
    out = np.empty(len(target_betas))
    for i, beta_t in enumerate(target_betas):
        alpha, N_acc_k = compute_mcmc_alpha(pool, beta_t, n_mcmc_steps, rng)
        rw = build_reweighted_pool(pool, N_acc_k, rng)

        log_alpha = np.log(np.clip(alpha, 1e-300, None))
        log_q_mix = logsumexp(rw["log_probs_matrix"] + log_alpha[None, :], axis=1)
        log_w = -beta_t * rw["energies"] - log_q_mix
        M = len(rw["energies"])
        log_Z_hat = logsumexp(log_w) - np.log(M)
        out[i] = -log_Z_hat / (beta_t * L ** 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    base = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2')
    kw = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'kacward_sampling-master')
    p.add_argument("--pool_path", default=f"{base}/sample_pool.npz")
    p.add_argument("--mhamis_fe", default=f"{base}/free_energy_results.txt",
                   help="reference K=69 run; supplies the target-beta grid")
    p.add_argument("--kacward_dense", default=f"{kw}/output/kacward_L64_0.0001.txt")
    p.add_argument("--L", type=int, default=64)
    p.add_argument("--subsets", type=int, nargs="+", default=[8, 16, 23, 35, 69])
    p.add_argument("--protocol", default="matched_total",
                   choices=["fixed_per_anchor", "matched_total"])
    p.add_argument("--n_mcmc_steps", type=int, default=92000)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out_dir", default=f"{base}/../amis_anchor_sweep")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    pool = load_pool(args.pool_path)
    K_full = pool["log_probs_matrix"].shape[1]
    S_full = len(pool["energies"]) // K_full
    print(f"[pool] K={K_full} anchors, {S_full} samples/anchor, "
          f"{len(pool['energies'])} total")

    # target grid + exact reference taken from the existing K=69 result file
    ref = np.loadtxt(args.mhamis_fe, skiprows=2)
    target_betas = ref[:, 0]
    f_exact = ref[:, 2]
    relerr_ref = ref[:, 3]
    print(f"[grid] {len(target_betas)} target betas in "
          f"[{target_betas.min():.4f}, {target_betas.max():.4f}]")

    rows = []
    for K in args.subsets:
        keep = np.unique(np.linspace(0, K_full - 1, K).round().astype(int))
        rng = np.random.default_rng(args.seed)
        sub = subset_pool(pool, keep, args.protocol, rng)
        f_hat = free_energy_mhamis(sub, target_betas, args.L,
                                   args.n_mcmc_steps, rng)
        err = np.abs(f_hat - f_exact) / np.abs(f_exact)
        g, w = window_stats(target_betas, err)
        rows.append((len(keep), sub["samples_per_anchor"]) + g + w)
        print(f"  K={len(keep):3d}  S/anchor={sub['samples_per_anchor']:6d}  "
              f"global med={g[0]:.4e} max={g[2]:.4e}  |  "
              f"bc med={w[0]:.4e} max={w[2]:.4e}")

        path = os.path.join(args.out_dir, f"amis_anchor_sweep_K{len(keep)}.txt")
        with open(path, "w") as fh:
            fh.write("# MH-AMIS free energy, anchor subset from the K=69 pool "
                     f"(no retraining); protocol={args.protocol}\n")
            fh.write(f"# K={len(keep)}  samples_per_anchor={sub['samples_per_anchor']}  "
                     f"anchor_betas={np.array2string(sub['betas'], precision=4)}\n")
            fh.write("# beta  f_mhamis  f_exact  rel_err\n")
            for b, fa, fe_, e in zip(target_betas, f_hat, f_exact, err):
                fh.write(f"{b:.6f}  {fa:.10f}  {fe_:.10f}  {e:.6e}\n")

    summary = os.path.join(args.out_dir, "amis_anchor_sweep.txt")
    with open(summary, "w") as fh:
        fh.write("# MH-AMIS anchor-density sweep (free energy relative error)\n")
        fh.write(f"# protocol={args.protocol}  n_mcmc_steps={args.n_mcmc_steps}  "
                 f"seed={args.seed}\n")
        fh.write("# Anchor subsets are index-subsampled from the jointly trained "
                 "K=69 pool; no model is retrained.\n")
        fh.write("# K  S_per_anchor  g_med  g_mean  g_max  bc_med  bc_mean  bc_max\n")
        for r in rows:
            fh.write("%4d %8d " % (r[0], r[1]) + " ".join("%.4e" % v for v in r[2:]) + "\n")
        gr, wr = window_stats(target_betas, relerr_ref)
        fh.write("# reference K=69 run (as reported in the paper): "
                 "g_med=%.4e g_mean=%.4e g_max=%.4e bc_med=%.4e bc_mean=%.4e bc_max=%.4e\n"
                 % (gr + wr))
    print(f"\nSaved: {summary}")


if __name__ == "__main__":
    main()
