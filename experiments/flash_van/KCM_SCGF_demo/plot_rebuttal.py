"""
Rebuttal figures for the KCM generality experiment.

Fig 1 (main, 3 panels)  -- the generality claim, on one line:
   (a) theta(s) reconstructed at L=16 vs the exact tilted generator
   (b) ESS/N: why several anchors are needed
   (c) the transferred anchor rule pays off (anchor-count ablation)

Fig 2 (supporting, 3 panels) -- robustness and the neural variant:
   (a) East model: the same picture for a different dynamics
   (b) neural proposals vs exact-Doob proposals at L=8
   (c) the learned field h_phi vs the exact Doob field
"""
import os, argparse, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5,
                     "legend.fontsize": 7.2, "axes.labelsize": 9})

C_EX = "k"; C_INF = "0.55"; C_SR = "tab:blue"; C_AM = "tab:orange"
C_UNI = "tab:green"; C_NE = "tab:purple"


def load(d, tag):
    x = np.loadtxt(os.path.join(d, f"scgf_{tag}.txt"))
    a = np.atleast_1d(np.loadtxt(os.path.join(d, f"anchors_{tag}.txt")))
    k = ("s th_ex th_inf th_sr th_det th_ad th_uni lo hi re_sr re_det re_ad "
         "re_uni ess_sr ess_det ess_ad ess_uni N_sr N_mu").split()
    return dict(zip(k, x.T)), a


def fig_main(out):
    d, anc = load("results_L16_FA_13anchors", "FA_L16_c0.5_t20.0")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))

    # ---- (a) SCGF reconstruction ------------------------------------
    ax = axes[0]
    s = d["s"]
    ax.plot(s, d["th_ex"], "-", color=C_EX, lw=2.2, zorder=3,
            label=r"exact $\theta_t(s)$  (sparse $e^{tW_s}$)")
    ax.plot(s, d["th_inf"], "--", color=C_INF, lw=1.2, zorder=2,
            label=r"$\theta_\infty(s)$  (leading eig $W_s$)")
    ax.plot(s, d["th_sr"], "o", ms=4.2, mfc="none", mew=1.1, color=C_SR, zorder=4,
            label=r"single reference ($s_{\rm ref}\!=\!0$)")
    ax.fill_between(s, d["lo"], d["hi"], color=C_AM, alpha=.45, lw=0, zorder=5)
    ax.plot(s, d["th_ad"], "s", ms=4.2, color=C_AM, zorder=6,
            label="MH-AMIS (13 anchors) $\\pm$ 95% CI")
    for x in anc:
        ax.axvline(x, color=C_UNI, ls=":", lw=.9, alpha=.6, zorder=1)
    ax.plot([], [], ls=":", color=C_UNI, lw=.9, label=r"anchors, $\sqrt{t\chi}$ rule")
    ax.set_xlabel("counting field $s$"); ax.set_ylabel(r"SCGF $\theta(s)$")
    ax.set_title(r"(a) 1D FA KCM, $L{=}16$: $\theta(s)$ with no Hamiltonian")
    ax.legend(loc="upper right", framealpha=.95); ax.grid(alpha=.25)

    ins = ax.inset_axes([0.44, 0.30, 0.38, 0.29])
    bad = d["ess_sr"] < 50
    ins.semilogy(s, d["re_sr"], "-", color=C_SR, lw=1.2)
    ins.semilogy(s[bad], d["re_sr"][bad], ".", color="0.6", ms=3)
    ins.semilogy(s, d["re_ad"], "-", color=C_AM, lw=1.2)
    ins.set_ylim(1e-6, 2e0); ins.tick_params(labelsize=6)
    ins.set_ylabel("rel. err", fontsize=6.5); ins.set_xlabel("$s$", fontsize=6.5, labelpad=0)
    ins.grid(alpha=.25)
    ins.text(.03, .80, "grey: ESS < 50", transform=ins.transAxes, fontsize=5.6, color="0.42")

    # ---- (b) ESS ------------------------------------------------------
    ax = axes[1]
    ax.semilogy(s, d["ess_sr"] / d["N_sr"], "o-", ms=3.4, mfc="none", color=C_SR,
                label="single reference")
    ax.semilogy(s, d["ess_uni"] / d["N_mu"], "^-", ms=3.4, color=C_UNI, alpha=.8,
                label="uniform mixture")
    ax.semilogy(s, d["ess_ad"] / d["N_mu"], "s-", ms=3.4, color=C_AM,
                label="MH-AMIS")
    ax.axhline(50 / d["N_mu"][0], color="0.6", ls="--", lw=1)
    ax.text(s[1], 50 / d["N_mu"][0] * 1.3, "ESS = 50 samples", fontsize=6.5, color="0.4")
    for x in anc:
        ax.axvline(x, color=C_UNI, ls=":", lw=.9, alpha=.55)
    ax.set_xlabel("counting field $s$"); ax.set_ylabel("ESS / N")
    ax.set_title("(b) Why several anchors are needed")
    ax.legend(loc="lower right"); ax.grid(alpha=.25)

    # ---- (c) anchor ablation ------------------------------------------
    ax = axes[2]
    for base, L, mk, col in (("anchor_ablation_FA_L16.txt", 16, "s", C_AM),
                             ("anchor_ablation_FA_L8.txt", 8, "o", C_SR)):
        fn = os.path.join("results_ablation", base)
        if not os.path.exists(fn):
            continue
        r = np.loadtxt(fn)
        extra = fn.replace("anchor_ablation", "anchor_dense")
        if os.path.exists(extra):
            r = np.vstack([r, np.loadtxt(extra)])
        r = r[np.argsort(r[:, 1])]
        ax.semilogy(r[:, 1], r[:, 10], mk + "-", ms=5, color=col, lw=1.6,
                    label=f"$L={L}$")
        # mark the value used in panels (a)-(b)
        used = 13 if L == 16 else 8
        i = int(np.argmin(np.abs(r[:, 1] - used)))
        ax.plot(r[i, 1], r[i, 10], mk, ms=11, mfc="none", mew=1.8, color=col)
    ax.axhline(50 / 12000, color="0.6", ls="--", lw=1)
    ax.text(4.2, 50 / 12000 * 1.35, "ESS = 50 samples", fontsize=6.8, color="0.4")
    ax.set_xlabel("number of anchors (fixed total budget $N=12000$)")
    ax.set_ylabel("min ESS / N over the swept range")
    ax.set_title(r"(c) Anchor count at fixed budget")
    ax.grid(alpha=.25)
    ax.legend(loc="lower right", title="open marker: value used in (a)-(b)",
              title_fontsize=6.4)

    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{out}.{e}", dpi=160)
    print("wrote", out + ".png")


def fig_support(out):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))

    # ---- (a) East ------------------------------------------------------
    ax = axes[0]
    d, anc = load("results_L16_East_11anchors", "East_L16_c0.5_t20.0")
    s = d["s"]
    ax.plot(s, d["th_ex"], "-", color=C_EX, lw=2.2, zorder=3, label=r"exact $\theta_t(s)$")
    ax.plot(s, d["th_sr"], "o", ms=4.2, mfc="none", mew=1.1, color=C_SR, zorder=4,
            label="single reference")
    ax.fill_between(s, d["lo"], d["hi"], color=C_AM, alpha=.45, lw=0, zorder=5)
    ax.plot(s, d["th_ad"], "s", ms=4.2, color=C_AM, zorder=6, label="MH-AMIS (11 anchors)")
    for x in anc:
        ax.axvline(x, color=C_UNI, ls=":", lw=.9, alpha=.55, zorder=1)
    ax.set_xlabel("counting field $s$"); ax.set_ylabel(r"SCGF $\theta(s)$")
    ax.set_title(r"(a) East model, $L{=}16$: different dynamics, same rule")
    ax.legend(loc="upper right"); ax.grid(alpha=.25)

    # ---- (b) neural vs exact-Doob proposals ----------------------------
    ax = axes[1]
    fn = "results_neural_L8/scgf_neural_FA_L8_c0.5_t20.0.txt"
    if os.path.exists(fn):
        n = np.loadtxt(fn)
        sn, exn, detn, unin, rdn, run_, edn, eun, Nn = n.T
        ax.semilogy(sn, rdn, "d-", ms=4, color=C_NE,
                    label=r"neural proposals ($h_\phi$ learned)")
    e = np.loadtxt("results_L8_eigDoob/scgf_FA_L8_c0.5_t20.0.txt")
    ax.semilogy(e[:, 0], e[:, 11], "s-", ms=4, color=C_AM,
                label="exact-Doob proposals")
    ax.semilogy(e[:, 0], e[:, 9], "o-", ms=4, mfc="none", color=C_SR,
                label="single reference")
    ax.set_ylim(1e-6, 3e0)
    ax.set_xlabel("counting field $s$"); ax.set_ylabel("relative error")
    ax.set_title(r"(b) $L{=}8$: learned vs exact optimal proposals")
    ax.legend(loc="lower right"); ax.grid(alpha=.25)
    ax.text(.02, .06, "single-ref dips to $10^{-16}$ at $s{=}0$, where it is exact "
            "by construction", transform=ax.transAxes, fontsize=5.8, color="0.4")

    # ---- (c) learned field vs exact Doob field -------------------------
    ax = axes[2]
    fn = "results_neural_L8/hfield_FA_L8_c0.5_t20.0.txt"
    if os.path.exists(fn):
        h = np.loadtxt(fn)
        # columns: anchor_index, s, weight, log_h_exact, log_h_net
        for j in sorted(set(h[:, 0].astype(int))):
            m = h[:, 0] == j
            w = h[m, 2]
            keep = w > 1e-6
            ax.scatter(h[m, 3][keep] - np.average(h[m, 3][keep], weights=w[keep]),
                       h[m, 4][keep] - np.average(h[m, 4][keep], weights=w[keep]),
                       s=6 + 300 * w[keep], alpha=.55,
                       label=f"$s={h[m,1][0]:+.2f}$")
        ax.text(.03, .90, "marker area $\\propto$ occupancy under the proposal",
                transform=ax.transAxes, fontsize=6.2, color="0.35")
        lim = ax.get_xlim()
        ax.plot(lim, lim, "k--", lw=1, alpha=.6)
        ax.set_xlabel(r"exact  $\log h(x)$  (centered)")
        ax.set_ylabel(r"learned  $\log h_\phi(x)$  (centered)")
        ax.set_title(r"(c) The network recovers the Doob field")
        ax.legend(loc="upper left", ncol=2, fontsize=6.2)
        ax.grid(alpha=.25)
    fig.tight_layout()
    for e_ in ("png", "pdf"):
        fig.savefig(f"{out}.{e_}", dpi=160)
    print("wrote", out + ".png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="both")
    a = ap.parse_args()
    os.makedirs("figs", exist_ok=True)
    if a.which in ("both", "main"):
        fig_main("figs/fig_kcm_main")
    if a.which in ("both", "support"):
        fig_support("figs/fig_kcm_support")
