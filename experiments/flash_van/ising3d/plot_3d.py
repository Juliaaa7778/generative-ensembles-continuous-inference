"""
Figure for the 3D Ising rebuttal experiment: free energy, its relative error,
derivative-free specific heat, and the ESS advantage over the uniform mixture.
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BETA_C_3D = 0.221654


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amis", type=str, default="out/amis_L4_pbc.json")
    ap.add_argument("--exact", type=str, default="out/exact_L4_pbc.txt")
    ap.add_argument("--out", type=str, default="fig_ising3d.pdf")
    a = ap.parse_args()

    d = json.load(open(a.amis))
    rows = d["rows"]
    ex = np.loadtxt(a.exact)
    b = np.array([r["beta"] for r in rows])
    f_mh = np.array([r["f_mh"] for r in rows])
    f_ex = np.array([r["f_exact"] for r in rows])
    e_mh = np.array([r["relerr_mh"] for r in rows])
    e_un = np.array([r["relerr_uni"] for r in rows])
    cv = np.array([r["Cv_mh"] for r in rows])
    ess_mh = np.array([r["ess_mh"] for r in rows])
    ess_un = np.array([r["ess_uni"] for r in rows])
    anchors = np.array(d["anchors"])

    # 95% stratified-bootstrap intervals, absent in older result files
    has_ci = "f_mh_lo" in rows[0]
    if has_ci:
        col = lambda k: np.array([r[k] for r in rows])
        f_lo, f_hi = col("f_mh_lo"), col("f_mh_hi")
        cv_lo, cv_hi = col("Cv_mh_lo"), col("Cv_mh_hi")
        emh_lo, emh_hi = col("ess_mh_lo"), col("ess_mh_hi")
        eun_lo, eun_hi = col("ess_uni_lo"), col("ess_uni_hi")

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # (a) free energy density with the error inset
    ax[0].plot(ex[:, 0], ex[:, 2], "k-", lw=1.6, label="Exact (transfer matrix)")
    ax[0].plot(b, f_mh, "--", color="crimson", lw=1.6, label="MH-AMIS")
    ax[0].set_xlabel(r"$\beta$")
    ax[0].set_ylabel(r"$f(\beta)$")
    ax[0].set_title(f"(a) 3D Ising, $L={d['L']}$ ({d['boundary']}), $N={d['N']}$")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ins = ax[0].inset_axes([0.42, 0.42, 0.55, 0.45])
    if has_ci:
        # On a log axis a band drawn from |f_lo-f_ex| to |f_hi-f_ex| floats above
        # the curve whenever the interval brackets f_ex (both ends are positive),
        # so plot the CI half-width as an explicit noise floor instead: the error
        # curves sitting at or below it are statistically consistent with zero.
        ins.semilogy(b, (f_hi - f_lo) / 2 / np.abs(f_ex), ":", color="gray",
                     lw=1.0, label="95% CI half-width")
    ins.semilogy(b, e_mh, "-", color="crimson", lw=1.2, label="MH-AMIS")
    ins.semilogy(b, e_un, "-", color="steelblue", lw=1.2, label="Uniform")
    ins.tick_params(labelsize=6)
    ins.set_ylabel("rel. err", fontsize=6)
    ins.legend(frameon=False, fontsize=5.5)

    # (b) derivative-free specific heat
    ax[1].plot(ex[:, 0], ex[:, 4], "k-", lw=1.6, label="Exact")
    if has_ci:
        ax[1].errorbar(b, cv, yerr=[cv - cv_lo, cv_hi - cv], fmt="o", ms=4,
                       color="crimson", mfc="none", elinewidth=0.9, capsize=1.5,
                       label="MH-AMIS (derivative-free)")
    else:
        ax[1].plot(b, cv, "o", ms=4, color="crimson", mfc="none",
                   label="MH-AMIS (derivative-free)")
    ax[1].axvline(BETA_C_3D, color="gray", ls=":", lw=1,
                  label=r"$\beta_c$ (bulk)")
    for k in anchors:
        ax[1].axvline(k, color="crimson", alpha=0.16, lw=0.8)
    ax[1].set_xlabel(r"$\beta$")
    ax[1].set_ylabel(r"$C_v/N$")
    ax[1].set_title("(b) Specific heat; ticks mark anchors")
    ax[1].legend(frameon=False, fontsize=8)

    # (c) ESS
    if has_ci:
        ax[2].fill_between(b, emh_lo, emh_hi, color="crimson", alpha=0.22, lw=0)
        ax[2].fill_between(b, eun_lo, eun_hi, color="steelblue", alpha=0.22, lw=0)
    ax[2].plot(b, ess_mh, "-", color="crimson", lw=1.6, label="MH-AMIS")
    ax[2].plot(b, ess_un, "-", color="steelblue", lw=1.6, label="Uniform mixture")
    ax[2].set_xlabel(r"$\beta$")
    ax[2].set_ylabel("ESS / N")
    ax[2].set_ylim(0, 1)
    ax[2].set_title("(c) Sampling efficiency"
                    + (" (95% CI)" if has_ci else ""))
    ax[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(a.out.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
    print(f"-> {a.out}")
    print(f"MH-AMIS  f rel.err median {np.median(e_mh):.2e}  max {e_mh.max():.2e}")
    print(f"Uniform  f rel.err median {np.median(e_un):.2e}  max {e_un.max():.2e}")
    print(f"ESS/N    MH {ess_mh.mean():.3f}  uniform {ess_un.mean():.3f}  "
          f"(ratio {ess_mh.mean()/ess_un.mean():.2f}x)")


if __name__ == "__main__":
    main()
