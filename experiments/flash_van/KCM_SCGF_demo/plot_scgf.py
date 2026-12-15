"""
Render the KCM SCGF demo figures from a results/scgf_*.txt file.
Analog of plot_fig1.py (SCGF curve + relative-error inset) and plot_fig3.py
(ESS diagnostics).
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", type=str, required=True,
                    help="path to results/scgf_*.txt")
    ap.add_argument("--anchors", type=str, default=None,
                    help="path to results/anchors_*.txt (optional)")
    args = ap.parse_args()

    d = np.loadtxt(args.result)
    # columns: s, theta_exact_t, theta_inf, theta_singleRef, theta_adaptive,
    #          relerr_sr, relerr_ad, ESS_sr, ESS_ad
    s = d[:, 0]; th_ex = d[:, 1]; th_inf = d[:, 2]
    th_sr = d[:, 3]; th_ad = d[:, 4]
    re_sr = d[:, 5]; re_ad = d[:, 6]; ess_sr = d[:, 7]; ess_ad = d[:, 8]
    anchors = np.loadtxt(args.anchors) if args.anchors and os.path.exists(args.anchors) else None
    base = os.path.splitext(args.result)[0]

    # ---- Fig 1: SCGF curve + rel-err inset --------------------------------
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(s, th_ex, "k-", lw=2, label=r"exact finite-time $\theta_t(s)$")
    ax.plot(s, th_inf, color="green", ls="--", lw=1,
            label=r"long-time $\theta_\infty(s)$ (eig $W_s$)")
    ax.plot(s, th_sr, "o", ms=3, alpha=.6, label="single-ref reweight (s=0)")
    ax.plot(s, th_ad, "s", ms=3, alpha=.6, label="adaptive multi-anchor")
    if anchors is not None:
        for a in np.atleast_1d(anchors):
            ax.axvline(a, color="gray", ls=":", lw=.8)
    ax.set_xlabel("counting field  s"); ax.set_ylabel(r"SCGF  $\theta(s)$")
    ax.legend(fontsize=8); ax.set_title("KCM dynamical SCGF by s-reweighting")

    ins = ax.inset_axes([0.55, 0.15, 0.4, 0.4])
    ins.semilogy(s, np.clip(re_sr, 1e-16, None), "o", ms=2, label="single-ref")
    ins.semilogy(s, np.clip(re_ad, 1e-16, None), "s", ms=2, label="adaptive")
    ins.set_title("rel. err", fontsize=7); ins.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(base + "_scgf.png", dpi=160)
    print("wrote", base + "_scgf.png")

    # ---- Fig 2: ESS vs s ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(s, ess_sr, "o-", ms=3, label="single-ref (s=0)")
    ax.plot(s, ess_ad, "s-", ms=3, label="adaptive multi-anchor")
    if anchors is not None:
        for a in np.atleast_1d(anchors):
            ax.axvline(a, color="gray", ls=":", lw=.8)
    ax.set_xlabel("counting field  s"); ax.set_ylabel("effective sample size")
    ax.legend(fontsize=8); ax.set_title("ESS: why anchors are needed away from s=0")
    fig.tight_layout(); fig.savefig(base + "_ess.png", dpi=160)
    print("wrote", base + "_ess.png")


if __name__ == "__main__":
    main()
