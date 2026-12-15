#!/usr/bin/env python
"""
The two figures requested, mirroring Fig. 1(a) and Fig. 4 of the paper but with
the MCMC + thermodynamic-integration reference standing in for the exact
solution (the 2D XY model has none).

  Fig A  (paper Fig. 1a):  logZ/N vs beta, MH-AMIS against the reference, with
         an inset of the pointwise relative error and bootstrap error bars.
  Fig B  (paper Fig. 4):   anchor-wise relative error of the free-energy
         density, |f_model - f_ref| / |f_ref|, at the K anchors.

Both panels shade the reference's own uncertainty band (err_f column). A
measured deviation is only meaningful above that band; below it the comparison
is measuring the reference, not the method. This is why the reference was
re-run at high precision -- see merge_ti.py output for the achieved floor.

VaTD is deliberately absent: the VaTD paper reports only the STD of its
per-sample free-energy estimator for XY, never a deviation from a reference, so
there is no comparable curve to overlay. Add one here once the authors supply
their f(beta) data.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline


def load_reference(path):
    d = np.loadtxt(path)
    b, logZ = d[:, 0], d[:, 2]
    f = d[:, 4]
    err_logZ = d[:, 5] if d.shape[1] > 5 else np.zeros_like(b)
    err_f = d[:, 6] if d.shape[1] > 6 else np.zeros_like(b)
    return dict(beta=b, logZ=logZ, f=f, err_logZ=err_logZ, err_f=err_f,
                cs_logZ=CubicSpline(b, logZ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--amis_continuous", required=True)
    p.add_argument("--amis_anchors", required=True)
    p.add_argument("--vfe", default=None,
                   help="training VFE table; adds the variational (pre-AMIS) "
                        "anchor error to Fig B")
    p.add_argument("--reference", required=True)
    p.add_argument("--L", type=int, default=16)
    p.add_argument("--out_dir", default="out/figs")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    N = args.L ** 2
    ref = load_reference(args.reference)

    cont = np.loadtxt(args.amis_continuous)
    keys = ("beta f logZ_per_site rel_std f_std ess_frac E_per_site "
            "Cv_per_site m2 f_boot_lo f_boot_hi f_boot_std").split()
    C = {k: cont[:, i] for i, k in enumerate(keys)}
    beta = C["beta"]

    # Reference on the AMIS grid, always via the spline on logZ: f carries a
    # 1/beta factor that interpolates badly, and interpolating f directly was
    # itself contributing up to 3e-3 of spurious "error".
    logZ_ref = ref["cs_logZ"](beta)
    f_ref = -logZ_ref / (beta * N)
    pos = ref["beta"] > 0
    err_f_rel = np.interp(beta, ref["beta"][pos],
                          np.abs(ref["err_f"] / ref["f"])[pos])

    logZ_amis = C["logZ_per_site"] * N
    rel_logZ = np.abs((logZ_amis - logZ_ref) / logZ_ref)
    rel_f = np.abs((C["f"] - f_ref) / f_ref)
    boot_rel = C["f_boot_std"] / np.abs(C["f"])

    # ---------------- Figure A: logZ/N with relative-error inset -------------
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(ref["beta"], ref["logZ"] / N, color="0.55", lw=3.0,
            label="MCMC + thermodynamic integration (reference)")
    ax.plot(beta, C["logZ_per_site"], "--", color="tab:blue", lw=1.8,
            label="MH-AMIS")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$\log Z / N$")
    ax.set_title(rf"2D XY, $L={args.L}$, PBC: partition function")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    axi = ax.inset_axes([0.52, 0.13, 0.44, 0.40])
    axi.fill_between(beta, err_f_rel, alpha=0.30, color="0.6", lw=0,
                     label="reference's own error")
    axi.errorbar(beta, rel_logZ, yerr=boot_rel, fmt="o", ms=2.4, lw=0.7,
                 color="tab:blue", capsize=1.2, label="MH-AMIS")
    axi.set_yscale("log")
    axi.set_xlabel(r"$\beta$", fontsize=8)
    axi.set_ylabel("rel. error", fontsize=8)
    axi.tick_params(labelsize=7)
    axi.grid(alpha=0.3)
    axi.legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    pa = f"{args.out_dir}/fig_xy_logZ.pdf"
    fig.savefig(pa, dpi=200)
    fig.savefig(pa.replace(".pdf", ".png"), dpi=200)
    print(f"saved {pa}")

    # ---------------- Figure B: anchor-wise relative error -------------------
    anc = np.loadtxt(args.amis_anchors)
    ab, af = anc[:, 0], anc[:, 1]
    f_ref_a = -ref["cs_logZ"](ab) / (ab * N)
    rel_a = np.abs((af - f_ref_a) / f_ref_a)

    fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
    band = ref["beta"] > 0.3
    ax2.fill_between(ref["beta"][band],
                     np.abs(ref["err_f"] / ref["f"])[band],
                     alpha=0.30, color="0.6", lw=0,
                     label="reference's own uncertainty")
    if args.vfe and os.path.isfile(args.vfe):
        v = np.loadtxt(args.vfe)
        f_ref_v = -ref["cs_logZ"](v[:, 0]) / (v[:, 0] * N)
        rel_v = np.abs((v[:, 1] - f_ref_v) / f_ref_v)
        ax2.plot(v[:, 0], rel_v, "s--", ms=5, lw=1.2, color="tab:orange",
                 label="variational (single anchor model, pre-AMIS)")
    ax2.plot(ab, rel_a, "o-", ms=6, lw=1.5, color="tab:blue",
             label="MH-AMIS at the anchors")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"$\beta$")
    ax2.set_ylabel(r"$|f - f_{\rm ref}| \, / \, |f_{\rm ref}|$")
    ax2.set_title(rf"2D XY, $L={args.L}$, PBC: anchor-wise free-energy error")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=9)
    fig2.tight_layout()
    pb = f"{args.out_dir}/fig_xy_anchor_error.pdf"
    fig2.savefig(pb, dpi=200)
    fig2.savefig(pb.replace(".pdf", ".png"), dpi=200)
    print(f"saved {pb}")

    # ---------------- numbers for the rebuttal text -------------------------
    txt = f"{args.out_dir}/xy_numbers.txt"
    with open(txt, "w") as fh:
        def emit(s):
            print(s)
            fh.write(s + "\n")
        emit("=" * 68)
        emit(f"2D XY L={args.L} PBC   (reference = MCMC + spline TI)")
        emit("=" * 68)
        emit(f"reference own uncertainty on f: median "
             f"{np.nanmedian(err_f_rel):.2e}  max {np.nanmax(err_f_rel):.2e}")
        emit("")
        emit("MH-AMIS at the K anchors, relative error of f:")
        emit(f"  min {rel_a.min():.2e}  median {np.median(rel_a):.2e}  "
             f"max {rel_a.max():.2e}")
        emit(f"  (worst anchor at beta={ab[rel_a.argmax()]:.3f})")
        emit("")
        emit("MH-AMIS on the continuous grid:")
        emit(f"  rel. error of f     : median {np.median(rel_f):.2e}  "
             f"max {rel_f.max():.2e}")
        emit(f"  rel. error of logZ  : median {np.median(rel_logZ):.2e}  "
             f"max {rel_logZ.max():.2e}")
        emit(f"  bootstrap stat. err : median {np.median(boot_rel):.2e}  "
             f"max {boot_rel.max():.2e}")
        emit(f"  ESS/N               : min {C['ess_frac'].min():.3f}  "
             f"median {np.median(C['ess_frac']):.3f}")
        emit("")
        above = rel_f > err_f_rel
        emit(f"targets where the deviation exceeds the reference floor: "
             f"{above.sum()}/{len(beta)}")
        if above.sum() == 0:
            emit("  -> every deviation is inside the reference's own error bar;")
            emit("     the measurement is reference-limited, quote it as an "
                 "upper bound.")
    print(f"\nsaved {txt}")


if __name__ == "__main__":
    main()
