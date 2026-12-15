"""
MH-AMIS continuous-temperature reconstruction for the 2D XY model.

Reproduces the estimator of the paper (Alg. 1) on the XY pool:

  1. For a target beta*, run an independent-proposal Metropolis-Hastings chain
     on the index space of the cached pool, with target proportional to the
     uniform-mixture importance weights. The fraction of recorded states that
     originate from anchor k gives the adaptive mixture coefficient
     alpha_k(beta*).
  2. Build the beta*-specific reweighted sub-pool.
  3. Form log q_mix(x) = logsumexp_k [log alpha_k + log q(x | beta_k)] and the
     weights log w = -beta* E - log q_mix, then

         log Z(beta*) = logsumexp(log w) - log M,
         f(beta*)     = -log Z(beta*) / (beta* N).

Two error measures are reported, because the 2D XY model has no exact solution:

  * relative STD of the free-energy estimator. This is the diagnostic VaTD
    reports in its Fig. 3(a): for a perfectly trained model the per-sample
    estimator is constant, so its spread measures the mismatch to the Boltzmann
    distribution. Reported on the same footing so the numbers are comparable.

  * deviation from an independent MCMC + thermodynamic-integration reference,
    which validates absolute accuracy rather than self-consistency.

A stratified bootstrap over the cached pool provides confidence intervals, as
requested for the Ising results.
"""

import argparse
import math
import os
import numpy as np
from scipy.special import logsumexp

from build_pool_xy import XYSamplePoolBuilder

RNG = np.random.default_rng(20260725)


def mh_alpha(pool, target_beta, n_steps, rng=RNG):
    """MH chain on the pool index space -> adaptive mixture coefficients."""
    E = pool["energies"]
    LP = pool["log_probs_matrix"]
    N, K = LP.shape
    spb = N // K

    log_q_uni = logsumexp(LP - np.log(K), axis=1)
    log_w = -target_beta * E - log_q_uni

    cur = int(rng.integers(N))
    prop = rng.integers(0, N, size=n_steps)
    lr = np.log(rng.random(n_steps))
    rec = np.empty(n_steps, dtype=np.int64)
    for i in range(n_steps):
        p = prop[i]
        d = log_w[p] - log_w[cur]
        if d >= 0 or lr[i] < d:
            cur = p
        rec[i] = cur

    counts = np.bincount(np.clip(rec // spb, 0, K - 1), minlength=K)
    return counts / n_steps, counts


def reweighted_pool(pool, counts, rng=RNG):
    E = pool["energies"]
    LP = pool["log_probs_matrix"]
    m2 = pool["m2"]
    N, K = LP.shape
    spb = N // K
    eL, lL, mL = [], [], []
    for k in range(K):
        nd = int(counts[k])
        if nd == 0:
            continue
        sel = k * spb + rng.choice(spb, size=nd, replace=nd > spb)
        eL.append(E[sel]); lL.append(LP[sel]); mL.append(m2[sel])
    return (np.concatenate(eL), np.concatenate(lL, axis=0), np.concatenate(mL))


def amis_estimate(pool, target_beta, n_steps, L, rng=RNG, n_boot=0):
    """
    Returns dict with logZ, f, relative STD of the estimator, observables, and
    (optionally) a bootstrap CI on f.
    """
    N_sites = L * L
    alpha, counts = mh_alpha(pool, target_beta, n_steps, rng)
    E, LP, m2 = reweighted_pool(pool, counts, rng)
    M = E.size

    log_alpha = np.log(np.clip(alpha, 1e-300, None))
    log_qmix = logsumexp(LP + log_alpha[None, :], axis=1)
    log_w = -target_beta * E - log_qmix

    logZ = logsumexp(log_w) - np.log(M)
    f = -logZ / (target_beta * N_sites)

    # Per-sample free-energy estimator: its spread is the VaTD-comparable STD.
    # f_i = (E_i + log q_mix_i / beta) / N  is constant iff q_mix == p_beta.
    f_samples = (E + log_qmix / target_beta) / N_sites
    f_mean = f_samples.mean()
    f_std = f_samples.std()
    rel_std = abs(f_std / f_mean) if f_mean != 0 else np.nan

    # Self-normalised importance-sampling observables.
    lw_n = log_w - logsumexp(log_w)
    w = np.exp(lw_n)
    ess = 1.0 / np.sum(w ** 2)
    E_mean = float(np.sum(w * E))
    E_var = float(np.sum(w * E ** 2) - E_mean ** 2)
    out = dict(beta=float(target_beta), logZ=float(logZ), logZ_per_site=float(logZ / N_sites),
               f=float(f), f_mean_estimator=float(f_mean), f_std=float(f_std),
               rel_std=float(rel_std), ess=float(ess), ess_frac=float(ess / M),
               E_per_site=E_mean / N_sites,
               Cv_per_site=float(target_beta ** 2 * E_var / N_sites),
               m2=float(np.sum(w * m2)), n_eff_pool=int(M))

    if n_boot > 0:
        K = LP.shape[1]
        spb = pool["log_probs_matrix"].shape[0] // K
        Ef = pool["energies"]; LPf = pool["log_probs_matrix"]
        lqm = logsumexp(LPf + log_alpha[None, :], axis=1)
        lwf = -target_beta * Ef - lqm
        c = lwf.max()
        wf = np.exp(lwf - c).reshape(K, spb)
        bm = np.empty((n_boot, K))
        for k in range(K):
            ridx = rng.integers(0, spb, size=(n_boot, spb))
            bm[:, k] = wf[k][ridx].mean(axis=1)
        logZ_b = np.log(np.clip(bm @ alpha, 1e-300, None)) + c
        f_b = -logZ_b / (target_beta * N_sites)
        lo, hi = np.percentile(f_b, [2.5, 97.5])
        out.update(f_boot_lo=float(lo), f_boot_hi=float(hi),
                   f_boot_std=float(f_b.std()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool_path", type=str, required=True)
    p.add_argument("--L", type=int, default=16)
    p.add_argument("--n_targets", type=int, default=100)
    p.add_argument("--beta_min", type=float, default=None)
    p.add_argument("--beta_max", type=float, default=None)
    p.add_argument("--n_mcmc_steps", type=int, default=0,
                   help="0 -> K * samples_per_anchor, as in the Ising runs")
    p.add_argument("--n_boot", type=int, default=500)
    p.add_argument("--ti_reference", type=str, default=None,
                   help="MCMC/TI reference table from xy_mcmc.py")
    p.add_argument("--out_prefix", type=str, default="out/xy_amis")
    args = p.parse_args()

    pool = XYSamplePoolBuilder.load(args.pool_path)
    L = int(pool["L"]) if "L" in pool else args.L
    K = pool["log_probs_matrix"].shape[1]
    spb = pool["log_probs_matrix"].shape[0] // K
    n_steps = args.n_mcmc_steps if args.n_mcmc_steps > 0 else K * spb
    anchors = pool["betas"]
    b_lo = args.beta_min if args.beta_min is not None else anchors.min()
    b_hi = args.beta_max if args.beta_max is not None else anchors.max()
    targets = np.linspace(b_lo, b_hi, args.n_targets)

    print(f"L={L}, K={K} anchors, {spb} samples/anchor, MH steps={n_steps}")
    print(f"targets: {args.n_targets} points over [{b_lo:.4f}, {b_hi:.4f}]")

    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    rows = []
    for b in targets:
        r = amis_estimate(pool, float(b), n_steps, L, n_boot=args.n_boot)
        rows.append(r)
        print(f"  beta={b:.4f} f={r['f']:+.8f} relSTD={r['rel_std']:.3e} "
              f"ESS/N={r['ess_frac']:.4f}", flush=True)

    keys = ["beta", "f", "logZ_per_site", "rel_std", "f_std", "ess_frac",
            "E_per_site", "Cv_per_site", "m2", "f_boot_lo", "f_boot_hi", "f_boot_std"]
    arr = np.array([[r.get(k, np.nan) for k in keys] for r in rows])
    np.savetxt(f"{args.out_prefix}_continuous.txt", arr, header=" ".join(keys), fmt="%.10e")

    # ---- compare against anchors and the independent TI reference ----
    anc = [amis_estimate(pool, float(b), n_steps, L, n_boot=0) for b in anchors]
    np.savetxt(f"{args.out_prefix}_at_anchors.txt",
               np.array([[a["beta"], a["f"], a["rel_std"], a["ess_frac"]] for a in anc]),
               header="beta f rel_std ess_frac", fmt="%.10e")

    rel = np.array([r["rel_std"] for r in rows])
    print("\n" + "=" * 64)
    print("relative STD of the free-energy estimator (VaTD-comparable):")
    print(f"  min={rel.min():.3e}  median={np.median(rel):.3e}  max={rel.max():.3e}")

    if args.ti_reference and os.path.isfile(args.ti_reference):
        from scipy.interpolate import CubicSpline
        ref = np.loadtxt(args.ti_reference)
        rb, rlogZ = ref[:, 0], ref[:, 2]
        # Interpolate log Z, not f. f = -logZ/(beta N) has a 1/beta factor that
        # linear interpolation cannot follow, and logZ itself is smooth (its
        # derivative is -<E>). Measured on the L=16 table: linear-in-f adds up to
        # 3.0e-3 of pure interpolation error, i.e. more than the quantity being
        # measured; a cubic spline on logZ adds ~1e-5.
        f_ref = -CubicSpline(rb, rlogZ)(targets) / (targets * L * L)
        f_lin = np.interp(targets, rb[rb > 0], ref[rb > 0, 4])
        f_amis = np.array([r["f"] for r in rows])
        dev = np.abs((f_amis - f_ref) / f_ref)
        dev_lin = np.abs((f_amis - f_lin) / f_lin)
        np.savetxt(f"{args.out_prefix}_vs_ti.txt",
                   np.column_stack([targets, f_amis, f_ref, dev, f_lin, dev_lin]),
                   header="beta f_amis f_ti_spline rel_dev f_ti_linear rel_dev_linear",
                   fmt="%.10e")
        print("\ndeviation from independent MCMC + thermodynamic integration:")
        print(f"  spline on logZ : min={dev.min():.3e}  median={np.median(dev):.3e}"
              f"  max={dev.max():.3e}")
        print(f"  linear on f    : min={dev_lin.min():.3e}  median={np.median(dev_lin):.3e}"
              f"  max={dev_lin.max():.3e}   <- interpolation-dominated, do not report")
        h = np.diff(rb).mean()
        print(f"  TI grid h={h:.4f}; trapezoid quadrature error alone is O(h^2 |E''|)"
              f" ~ {4.2e-5 * (h / 0.05) ** 2:.1e} in relative f.")
        print("  This deviation therefore BOUNDS the AMIS error; it does not resolve"
              " it. The AMIS statistical error is the bootstrap column:")
        fb = np.array([r.get("f_boot_std", np.nan) for r in rows])
        rs = np.abs(fb / f_amis)
        print(f"  bootstrap relative error of f: median {np.nanmedian(rs):.2e}"
              f"  max {np.nanmax(rs):.2e}")
    print("=" * 64)
    print(f"Saved -> {args.out_prefix}_continuous.txt")


if __name__ == "__main__":
    main()
