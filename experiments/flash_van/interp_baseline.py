#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
interp_baseline.py
==================
Reviewer-requested baseline (NeurIPS rebuttal):

    "train discrete models at some discrete temperatures and directly
     ensemble or interpolate them for uncovered target temperatures."

This script implements the *interpolate* half of that request as a fair,
zero-extra-training baseline and compares it head-to-head with MH-AMIS on the
SAME target beta grid and against the SAME exact reference (Kac-Ward).

Two flavours of the naive interpolation baseline are produced:

  (I)  "Interp-obs":  take the per-anchor observable estimates (free energy f
       and specific heat C_v produced by the discrete/VAN model at each of the
       K=69 anchor temperatures) and cubic-spline them onto the target grid.
       This is literally "compute observables at anchors, interpolate to
       uncovered betas".

  (II) "Deriv-f":     take the per-anchor free energy, build a smooth spline of
       the thermodynamic potential phi(beta)=beta*f(beta)=-lnZ/N, and obtain
       C_v by numerically differentiating that interpolated surface
       (C_v = -beta^2 d^2 phi/dbeta^2). This is the standard physics route that
       our paper argues against (avoids differentiating an interpolated FES).

We also report an *idealized* variant of (I) that interpolates the EXACT
anchor values (zero model/statistical noise at anchors) to isolate the pure
interpolation error from anchor-estimation error.

Outputs (written to --out_dir, default ./out/interp_baseline):
  - interp_baseline_free_energy.txt   (beta, relerr_MHAMIS, relerr_interp, relerr_interp_exactanchor)
  - interp_baseline_cv.txt            (beta, relerr_MHAMIS, relerr_interp_obs, relerr_deriv_f, relerr_interp_exactanchor)
  - interp_baseline_summary.txt       (median / mean / max, global + near-beta_c window)
  - fig_interp_baseline.pdf / .png    (two-panel relative-error figure)

No new training or sampling is required: everything reuses existing anchor
estimates + the exact Kac-Ward reference.
"""
from pathlib import Path as _PortablePath  # repository-relative execution

import os
import argparse
import numpy as np
from scipy.interpolate import CubicSpline

BETA_C = 0.44069  # 2D Ising critical inverse temperature


def _load(path, **kw):
    return np.loadtxt(path, **kw)


def rel_err(approx, exact):
    approx = np.asarray(approx, dtype=float)
    exact = np.asarray(exact, dtype=float)
    return np.abs(approx - exact) / np.abs(exact)


def window_stats(beta, err, lo=0.40, hi=0.48):
    """Return (median, mean, max) globally and within a near-critical window."""
    beta = np.asarray(beta)
    err = np.asarray(err)
    g = (np.median(err), np.mean(err), np.max(err))
    m = (beta > lo) & (beta < hi)
    if m.sum() == 0:
        w = (np.nan, np.nan, np.nan)
    else:
        w = (np.median(err[m]), np.mean(err[m]), np.max(err[m]))
    return g, w


def load_inputs(args):
    """Load exact reference, anchors, per-anchor estimates, and MH-AMIS results."""
    d = {}

    # --- exact dense Kac-Ward reference: beta, logZ/N, F/N, E/N, Cv ---
    dense = _load(args.kacward_dense, comments="#")
    d["dense_beta"] = dense[:, 0]
    d["dense_f"] = dense[:, 2]
    d["dense_e"] = dense[:, 3]
    d["dense_cv"] = dense[:, 4]
    # exact interpolators (dense grid -> essentially ground truth at any beta)
    d["f_exact_of"] = CubicSpline(dense[:, 0], dense[:, 2])
    d["cv_exact_of"] = CubicSpline(dense[:, 0], dense[:, 4])

    # --- anchor betas (K=69) ---
    anc = _load(args.anchor_betas, comments="#")
    d["anchor_beta"] = np.sort(anc)

    # --- exact f at anchors (for idealized noise-free interpolation) ---
    ex = _load(args.exact_anchor)  # cols: L beta lnZ f
    order = np.argsort(ex[:, 1])
    d["anchor_beta_exact"] = ex[order, 1]
    d["anchor_f_exact"] = ex[order, 3]

    # --- per-anchor MODEL free energy estimate (VAN, from *_vfe_multitemp) ---
    vfe = _load(args.anchor_vfe, comments="#")  # beta, f, f_std
    order = np.argsort(vfe[:, 0])
    d["anchor_beta_f"] = vfe[order, 0]
    d["anchor_f_model"] = vfe[order, 1]

    # --- per-anchor MODEL specific-heat estimate (AMIS at anchors) ---
    tcv = _load(args.anchor_cv, skiprows=2)  # beta, AMIS_Cv
    order = np.argsort(tcv[:, 0])
    d["anchor_beta_cv"] = tcv[order, 0]
    d["anchor_cv_model"] = tcv[order, 1]

    # --- MH-AMIS free-energy results on target grid: beta, f_amis, f_exact, relerr ---
    fr = _load(args.mhamis_fe, skiprows=2)
    d["fe_beta"] = fr[:, 0]
    d["fe_amis"] = fr[:, 1]
    d["fe_exact_col"] = fr[:, 2]
    d["fe_relerr_amis"] = fr[:, 3]

    # --- MH-AMIS specific-heat results on target grid: beta, AMIS_Cv ---
    cv = _load(args.mhamis_cv, skiprows=2)
    d["cv_beta"] = cv[:, 0]
    d["cv_amis"] = cv[:, 1]

    return d


def compute_free_energy_panel(d):
    """Free energy: MH-AMIS vs naive interpolation on the MH-AMIS target grid."""
    tb = d["fe_beta"]
    f_exact = d["f_exact_of"](tb)  # ground truth at targets

    # Baseline (I): interpolate the MODEL per-anchor free energy to targets.
    sp_model = CubicSpline(d["anchor_beta_f"], d["anchor_f_model"])
    f_interp_model = sp_model(tb)

    # Idealized: interpolate the EXACT per-anchor free energy (no anchor noise).
    sp_exact = CubicSpline(d["anchor_beta_exact"], d["anchor_f_exact"])
    f_interp_exact = sp_exact(tb)

    out = {
        "beta": tb,
        "relerr_mhamis": d["fe_relerr_amis"],
        "relerr_interp_model": rel_err(f_interp_model, f_exact),
        "relerr_interp_exact": rel_err(f_interp_exact, f_exact),
    }
    return out


def compute_cv_panel(d):
    """Specific heat: MH-AMIS vs (I) interp-obs and (II) deriv-of-interpolated-f."""
    tb = d["cv_beta"]
    cv_exact = d["cv_exact_of"](tb)  # ground truth at targets

    # MH-AMIS Cv relative error.
    relerr_mhamis = rel_err(d["cv_amis"], cv_exact)

    # Baseline (I): directly interpolate the MODEL per-anchor Cv estimates.
    sp_cv_model = CubicSpline(d["anchor_beta_cv"], d["anchor_cv_model"])
    cv_interp_model = sp_cv_model(tb)
    relerr_interp_obs = rel_err(cv_interp_model, cv_exact)

    # Idealized (I): interpolate the EXACT per-anchor Cv (from exact interpolant).
    cv_anchor_exact = d["cv_exact_of"](d["anchor_beta_cv"])
    sp_cv_exact = CubicSpline(d["anchor_beta_cv"], cv_anchor_exact)
    cv_interp_exact = sp_cv_exact(tb)
    relerr_interp_exact = rel_err(cv_interp_exact, cv_exact)

    # Baseline (II): C_v by differentiating the interpolated free-energy surface.
    #   thermodynamic potential phi(beta) = beta * f(beta) = -lnZ/N
    #   E/N = d phi / d beta ; C_v = -beta^2 d^2 phi / d beta^2
    # Use the MODEL per-anchor free energy (this is the physics-standard route
    # our paper argues against: differentiating an interpolated FES).
    ba = d["anchor_beta_f"]
    phi_anchor = ba * d["anchor_f_model"]
    sp_phi = CubicSpline(ba, phi_anchor)
    d2phi = sp_phi(tb, 2)
    cv_deriv = -(tb ** 2) * d2phi
    relerr_deriv_f = rel_err(cv_deriv, cv_exact)

    out = {
        "beta": tb,
        "relerr_mhamis": relerr_mhamis,
        "relerr_interp_obs": relerr_interp_obs,
        "relerr_deriv_f": relerr_deriv_f,
        "relerr_interp_exact": relerr_interp_exact,
        "cv_amis": d["cv_amis"],
        "cv_interp_model": cv_interp_model,
        "cv_deriv": cv_deriv,
        "cv_exact": cv_exact,
    }
    return out


def anchor_sweep(d, subsets=(8, 16, 23, 35, 69)):
    """
    Fairness / density study requested by the reviewer's "some discrete
    temperatures" phrasing. In the reviewer's setting each anchor is a
    SEPARATELY TRAINED discrete model, so using all 69 anchors would mean 69
    independent trainings -- unrealistic. We therefore sub-sample the anchor
    set to K in {8,16,23,35,69}, interpolate the EXACT anchor observables
    (idealized, noise-free upper bound on how good interpolation can be) onto
    the dense MH-AMIS Cv target grid, and report the relative error vs exact.

    Using exact anchor values makes this a *best case* for the interpolation
    baseline: any degradation here is pure interpolation error and cannot be
    blamed on a weak generative model. MH-AMIS uses the SINGLE shared model and
    is shown for reference on the same grid.
    """
    tb = d["cv_beta"]
    cv_exact = d["cv_exact_of"](tb)
    anchors_full = d["anchor_beta"]
    rows = []
    for K in subsets:
        # evenly spaced subset (by index) that always keeps both endpoints
        idx = np.linspace(0, len(anchors_full) - 1, K).round().astype(int)
        idx = np.unique(idx)
        ba = anchors_full[idx]
        cva = d["cv_exact_of"](ba)          # exact Cv at the K anchors
        fa = d["f_exact_of"](ba)            # exact f at the K anchors
        # (I) interpolate observable C_v directly
        cv_i = CubicSpline(ba, cva)(tb)
        e_obs = rel_err(cv_i, cv_exact)
        # (II) differentiate interpolated free-energy surface phi=beta*f
        phi = ba * fa
        d2 = CubicSpline(ba, phi)(tb, 2)
        cv_d = -(tb ** 2) * d2
        e_drv = rel_err(cv_d, cv_exact)
        (gm_o, mn_o, mx_o), (wm_o, _, _) = window_stats(tb, e_obs)
        (gm_d, mn_d, mx_d), (wm_d, _, _) = window_stats(tb, e_drv)
        rows.append((len(ba), gm_o, mx_o, wm_o, gm_d, mx_d, wm_d))
    return rows


def anchor_sweep_fe(d, subsets=(8, 16, 23, 35, 69)):
    """
    Free-energy anchor-density sweep (the quantity emphasized in the reply).

    For each anchor count K, interpolate the free energy onto the MH-AMIS
    free-energy target grid and report the relative error vs exact, both
    globally and in the near-critical window. We report two variants:
      - model anchors : interpolate the VAN per-anchor free-energy estimates
                        (only available for the full K=69 set)
      - exact anchors : interpolate the exact anchor free energies (idealized
                        upper bound on interpolation, maximally favorable).
    MH-AMIS reference on the same grid is added by the caller.
    """
    tb = d["fe_beta"]
    f_exact = d["f_exact_of"](tb)
    anchors_full = d["anchor_beta"]
    rows = []
    for K in subsets:
        idx = np.unique(np.linspace(0, len(anchors_full) - 1, K).round().astype(int))
        ba = anchors_full[idx]
        fa = d["f_exact_of"](ba)                 # exact f at the K anchors
        f_i = CubicSpline(ba, fa)(tb)
        e = rel_err(f_i, f_exact)
        (gm, mn, mx), (wm, wmn, wmx) = window_stats(tb, e)
        rows.append((len(ba), gm, mn, mx, wm, wmn, wmx))
    return rows


def anchor_sweep_fe_model(d, subsets=(8, 16, 23, 35, 69)):
    """
    REALISTIC free-energy sweep: sub-sample the model's OWN per-anchor free
    energy estimates (which carry ~1e-7..1e-6 model error each) and interpolate
    them. This is the honest baseline at fixed K -- no counterfactual exact
    anchors. The K=69 row is exactly the interpolation baseline reported in the
    main comparison; smaller K shows accuracy degrading as anchors thin out.
    """
    tb = d["fe_beta"]
    f_exact = d["f_exact_of"](tb)
    ba_all = d["anchor_beta_f"]
    fa_all = d["anchor_f_model"]
    rows = []
    for K in subsets:
        idx = np.unique(np.linspace(0, len(ba_all) - 1, K).round().astype(int))
        ba, fa = ba_all[idx], fa_all[idx]
        f_i = CubicSpline(ba, fa)(tb)
        e = rel_err(f_i, f_exact)
        (gm, mn, mx), (wm, wmn, wmx) = window_stats(tb, e)
        rows.append((len(ba), gm, mn, mx, wm, wmn, wmx))
    return rows


def save_sweep_fe(rows, mhamis_stats, out_dir):
    path = os.path.join(out_dir, "interp_baseline_fe_anchor_sweep.txt")
    with open(path, "w") as f:
        f.write("# Free-energy relative error vs exact (exact-anchor idealized upper bound)\n")
        f.write("# K  global_median  global_mean  global_max  bc_median  bc_mean  bc_max\n")
        for r in rows:
            f.write("%3d  %.4e  %.4e  %.4e  %.4e  %.4e  %.4e\n" % r)
        f.write("# MH-AMIS (single shared model, K=69 pool):\n")
        f.write("# global_median  global_mean  global_max  bc_median  bc_mean  bc_max\n")
        f.write("# %.4e  %.4e  %.4e  %.4e  %.4e  %.4e\n" % mhamis_stats)
    print("\n[Free-energy anchor-density sweep, exact-anchor idealized upper bound]")
    print("  K   global(med/mean/max)            near-bc(med/mean/max)")
    for r in rows:
        print("%3d   %.2e %.2e %.2e     %.2e %.2e %.2e"
              % (r[0], r[1], r[2], r[3], r[4], r[5], r[6]))
    print("MHA   %.2e %.2e %.2e     %.2e %.2e %.2e" % mhamis_stats)
    return path


def save_sweep(rows, out_dir):
    path = os.path.join(out_dir, "interp_baseline_anchor_sweep.txt")
    hdr = ("# K  interpObs_med  interpObs_max  interpObs_med@bc  "
           "derivF_med  derivF_max  derivF_med@bc   (exact-anchor upper bound)\n")
    with open(path, "w") as f:
        f.write(hdr)
        for r in rows:
            f.write("%3d  %.4e  %.4e  %.4e   %.4e  %.4e  %.4e\n" % r)
    print("\n[Anchor-density sweep on C_v, exact-anchor idealized upper bound]")
    print("  K   interpObs(med/max/@bc)         derivF(med/max/@bc)")
    for r in rows:
        print("%3d   %.2e %.2e %.2e     %.2e %.2e %.2e"
              % (r[0], r[1], r[2], r[3], r[4], r[5], r[6]))
    return path


def save_tables(fe, cv, out_dir):
    fpath = os.path.join(out_dir, "interp_baseline_free_energy.txt")
    with open(fpath, "w") as f:
        f.write("# beta  relerr_MHAMIS  relerr_interp_model  relerr_interp_exactanchor\n")
        for i in range(len(fe["beta"])):
            f.write(f"{fe['beta'][i]:.6f} {fe['relerr_mhamis'][i]:.6e} "
                    f"{fe['relerr_interp_model'][i]:.6e} {fe['relerr_interp_exact'][i]:.6e}\n")

    cpath = os.path.join(out_dir, "interp_baseline_cv.txt")
    with open(cpath, "w") as f:
        f.write("# beta  relerr_MHAMIS  relerr_interp_obs  relerr_deriv_f  relerr_interp_exactanchor\n")
        for i in range(len(cv["beta"])):
            f.write(f"{cv['beta'][i]:.6f} {cv['relerr_mhamis'][i]:.6e} "
                    f"{cv['relerr_interp_obs'][i]:.6e} {cv['relerr_deriv_f'][i]:.6e} "
                    f"{cv['relerr_interp_exact'][i]:.6e}\n")
    return fpath, cpath


def save_summary(fe, cv, out_dir):
    spath = os.path.join(out_dir, "interp_baseline_summary.txt")
    lines = []
    lines.append("Relative-error summary  (global | near beta_c in (0.40,0.48))")
    lines.append("=" * 78)

    def block(title, beta, err):
        g, w = window_stats(beta, err)
        return (f"{title:<34s} "
                f"med={g[0]:.3e} mean={g[1]:.3e} max={g[2]:.3e} | "
                f"med={w[0]:.3e} mean={w[1]:.3e} max={w[2]:.3e}")

    lines.append("")
    lines.append("[Free energy f]  target grid: %d betas" % len(fe["beta"]))
    lines.append(block("MH-AMIS", fe["beta"], fe["relerr_mhamis"]))
    lines.append(block("Interp (model anchors)", fe["beta"], fe["relerr_interp_model"]))
    lines.append(block("Interp (exact anchors)", fe["beta"], fe["relerr_interp_exact"]))

    lines.append("")
    lines.append("[Specific heat C_v]  target grid: %d betas" % len(cv["beta"]))
    lines.append(block("MH-AMIS", cv["beta"], cv["relerr_mhamis"]))
    lines.append(block("Interp-obs (model anchors)", cv["beta"], cv["relerr_interp_obs"]))
    lines.append(block("Interp-obs (exact anchors)", cv["beta"], cv["relerr_interp_exact"]))
    lines.append(block("Deriv-f (2nd deriv of FES)", cv["beta"], cv["relerr_deriv_f"]))

    txt = "\n".join(lines) + "\n"
    with open(spath, "w") as f:
        f.write(txt)
    print(txt)
    return spath


def make_figure(fe, cv, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.1,
    })

    # Colorblind-safe: MH-AMIS teal, interpolation baselines warm/purple.
    c_amis = "#0072B2"
    c_interp = "#D55E00"
    c_deriv = "#CC79A7"
    c_ideal = "#999999"

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))

    # ---- Free energy panel ----
    ax = axes[0]
    ax.plot(fe["beta"], np.clip(fe["relerr_mhamis"], 1e-12, None),
            "-o", color=c_amis, markersize=2.2, label="MH-AMIS (ours)")
    ax.plot(fe["beta"], np.clip(fe["relerr_interp_model"], 1e-12, None),
            "-s", color=c_interp, markersize=2.2, label="Interp anchors (model)")
    ax.plot(fe["beta"], np.clip(fe["relerr_interp_exact"], 1e-12, None),
            "--", color=c_ideal, label="Interp anchors (exact, idealized)")
    ax.axvline(BETA_C, color="k", lw=0.7, ls=":", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$|f-f_{\mathrm{exact}}|/|f_{\mathrm{exact}}|$")
    ax.set_title("Free energy", fontsize=9)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.legend(frameon=False, loc="upper left", handlelength=1.6)

    # ---- Specific heat panel ----
    ax = axes[1]
    ax.plot(cv["beta"], np.clip(cv["relerr_mhamis"], 1e-12, None),
            "-o", color=c_amis, markersize=2.0, label="MH-AMIS (ours)")
    ax.plot(cv["beta"], np.clip(cv["relerr_interp_obs"], 1e-12, None),
            "-s", color=c_interp, markersize=2.0, label="Interp-obs (model)")
    ax.plot(cv["beta"], np.clip(cv["relerr_deriv_f"], 1e-12, None),
            "-^", color=c_deriv, markersize=2.0, label=r"Deriv-$f$ ($\partial^2$ FES)")
    ax.axvline(BETA_C, color="k", lw=0.7, ls=":", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$|C_v-C_v^{\mathrm{exact}}|/|C_v^{\mathrm{exact}}|$")
    ax.set_title("Specific heat", fontsize=9)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)

    fig.tight_layout(pad=0.4)
    pdf = os.path.join(out_dir, "fig_interp_baseline.pdf")
    png = os.path.join(out_dir, "fig_interp_baseline.png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {pdf}\n              {png}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    base = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2')
    kw = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'kacward_sampling-master')
    p.add_argument("--kacward_dense", default=f"{kw}/output/kacward_L64_0.0001.txt")
    p.add_argument("--anchor_betas", default=f"{kw}/selected_betas_L64.txt")
    p.add_argument("--exact_anchor", default=f"{kw}/output/L64_exact.txt")
    p.add_argument("--anchor_vfe",
                   default=f"{base}/L64_OBC_multitemp_seed11_vfe_multitemp.txt")
    p.add_argument("--anchor_cv", default=f"{base}/training_points_cv.txt")
    p.add_argument("--mhamis_fe", default=f"{base}/free_energy_results.txt")
    p.add_argument("--mhamis_cv", default=f"{base}/specific_heat_data.txt")
    p.add_argument("--out_dir",
                   default=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/interp_baseline'))
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    d = load_inputs(args)
    # per-anchor accuracy of the single shared model (supports "one model, all anchors")
    _rel = rel_err(d["anchor_f_model"], d["anchor_f_exact"])
    print("[single shared model: free energy AT the 69 anchors vs exact] "
          "median=%.2e mean=%.2e max=%.2e" % (np.median(_rel), _rel.mean(), _rel.max()))
    fe = compute_free_energy_panel(d)
    cv = compute_cv_panel(d)
    fp, cp = save_tables(fe, cv, args.out_dir)
    sp = save_summary(fe, cv, args.out_dir)
    rows = anchor_sweep(d)
    swp = save_sweep(rows, args.out_dir)
    # Free-energy anchor-density sweep + MH-AMIS reference stats on same grid
    fe_rows = anchor_sweep_fe(d)
    g, w = window_stats(fe["beta"], fe["relerr_mhamis"])
    mhamis_stats = (g[0], g[1], g[2], w[0], w[1], w[2])
    swp_fe = save_sweep_fe(fe_rows, mhamis_stats, args.out_dir)
    # Realistic (model-anchor) free-energy sweep
    fe_rows_m = anchor_sweep_fe_model(d)
    print("\n[Free-energy anchor-density sweep, REALISTIC model anchors]")
    print("  K   global(med/mean/max)            near-bc(med/mean/max)")
    for r in fe_rows_m:
        print("%3d   %.2e %.2e %.2e     %.2e %.2e %.2e"
              % (r[0], r[1], r[2], r[3], r[4], r[5], r[6]))
    print("MHA   %.2e %.2e %.2e     %.2e %.2e %.2e" % mhamis_stats)
    with open(os.path.join(args.out_dir, "interp_baseline_fe_anchor_sweep_model.txt"), "w") as f:
        f.write("# REALISTIC model-anchor free-energy interpolation sweep\n")
        f.write("# K  global_median  global_mean  global_max  bc_median  bc_mean  bc_max\n")
        for r in fe_rows_m:
            f.write("%3d  %.4e  %.4e  %.4e  %.4e  %.4e  %.4e\n" % r)
        f.write("# MH-AMIS: %.4e  %.4e  %.4e  %.4e  %.4e  %.4e\n" % mhamis_stats)
    make_figure(fe, cv, args.out_dir)
    print(f"\nTables: {fp}\n        {cp}\nSummary: {sp}\nSweep(Cv): {swp}\nSweep(f): {swp_fe}")


if __name__ == "__main__":
    main()
