#!/usr/bin/env python3
"""
Figures for the external-field experiment.

  fig_field_plane.pdf   log10 relative error of f over the (K, B) plane, with
                        anchor positions overlaid and B = 0 marked
  fig_field_obs.pdf     m(K, B) and chi(K, B) against exact, plus their errors
  fig_field_firstorder.pdf  the h -> 0 first-order line at K > Kc: m, and
                        ESS/N for MH-AMIS vs Uni-AMIS
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KEYS = ["K", "B", "f", "f_exact", "rel_dev", "m", "m_exact", "m_abs_dev",
        "chi", "chi_exact", "chi_rel_dev", "logZ", "ess_frac",
        "n_anchor_eff", "f_boot_std", "f_boot_lo", "f_boot_hi"]
KC = 0.5 * np.log(1 + np.sqrt(2))
NSPIN = 256  # L = 16


def load(path):
    a = np.loadtxt(path)
    return {k: a[:, i] for i, k in enumerate(KEYS)}


def grid(d, key):
    Ks = np.unique(d["K"])
    Bs = np.unique(d["B"])
    Z = np.full((Ks.size, Bs.size), np.nan)
    for i in range(d["K"].size):
        Z[np.searchsorted(Ks, d["K"][i]), np.searchsorted(Bs, d["B"][i])] = d[key][i]
    return Ks, Bs, Z


def fig_plane(d, anchors, out):
    Ks, Bs, Z = grid(d, "rel_dev")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
    pc = ax[0].pcolormesh(Bs, Ks, np.log10(Z), shading="nearest", cmap="viridis")
    fig.colorbar(pc, ax=ax[0], label=r"$\log_{10}$ rel. error of $f$")
    if anchors is not None:
        ax[0].plot(anchors[:, 1], anchors[:, 0], "w.", ms=5, label="anchors")
        ax[0].legend(loc="upper right", fontsize=8, framealpha=0.6)
    ax[0].axhline(KC, color="w", ls="--", lw=0.8)
    ax[0].axvline(0.0, color="w", ls=":", lw=0.8)
    ax[0].set_xlabel(r"$B=\beta h$")
    ax[0].set_ylabel(r"$K=\beta$")
    ax[0].set_title(r"relative error of $f(K,B)$, MH-AMIS")

    for B in np.unique(d["B"])[::4]:
        s = d["B"] == B
        o = np.argsort(d["K"][s])
        ax[1].semilogy(d["K"][s][o], d["rel_dev"][s][o], ".-", ms=4, lw=1,
                       label=f"$B$={B:+.2f}")
    ax[1].axvline(KC, color="k", ls="--", lw=0.8, label=r"$K_c$ (bulk)")
    ax[1].set_xlabel(r"$K=\beta$")
    ax[1].set_ylabel(r"rel. error of $f$")
    ax[1].legend(fontsize=7, ncol=2)
    ax[1].set_title("error vs $K$ at fixed field")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=140)
    print("wrote", out)


def fig_obs(d, out):
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.4))
    Bsel = np.unique(d["B"])
    Bsel = Bsel[np.argsort(np.abs(Bsel))][:9]
    for B in sorted(Bsel):
        s = d["B"] == B
        o = np.argsort(d["K"][s])
        c = plt.cm.coolwarm((B - Bsel.min()) / (Bsel.max() - Bsel.min() + 1e-12))
        lab = rf"$B={B:+.2f}$"
        ax[0, 0].plot(d["K"][s][o], d["m"][s][o], ".", ms=5, color=c)
        ax[0, 0].plot(d["K"][s][o], d["m_exact"][s][o], "-", lw=0.8, color=c,
                      label=lab)
        ax[0, 1].plot(d["K"][s][o], d["chi"][s][o], ".", ms=5, color=c)
        ax[0, 1].plot(d["K"][s][o], d["chi_exact"][s][o], "-", lw=0.8, color=c,
                      label=lab)
        # sqrt(<m^2>) recovered from chi: the order parameter that stays finite
        # at B = 0, where <m> vanishes by the exact s -> -s symmetry of the
        # finite lattice. Drawn prominently at B = 0 -- that curve is the whole
        # reason <m> = 0 there is physics and not a bug.
        rms = np.sqrt(d["chi"][s][o] / (d["K"][s][o] * NSPIN)
                      + d["m"][s][o] ** 2)
        if abs(B) < 1e-12:
            ax[0, 0].plot(d["K"][s][o], rms, "--", lw=2.0, color="tab:green",
                          zorder=5,
                          label=r"$\sqrt{\langle m^2\rangle}$ at $B=0$")
        else:
            ax[0, 0].plot(d["K"][s][o], rms, ":", lw=0.8, color=c, alpha=0.55)
    ax[0, 0].annotate(r"$\langle m\rangle=0$ at $B=0$: exact $s\to-s$"
                      "\n"
                      r"symmetry of the finite lattice",
                      xy=(0.36, 0.0), xytext=(0.45, -0.42), fontsize=7,
                      arrowprops=dict(arrowstyle="->", lw=0.7, color="0.35"),
                      color="0.25")
    ax[0, 0].set_xlabel(r"$K=\beta$"); ax[0, 0].set_ylabel(r"$m$")
    ax[0, 0].set_title(r"magnetisation vs $K$, one curve per field $B=\beta h$"
                       "\n"
                       r"dots MH-AMIS, lines exact TM, dotted $\sqrt{\langle m^2\rangle}$")
    ax[0, 1].set_xlabel(r"$K=\beta$"); ax[0, 1].set_ylabel(r"$\chi$")
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title(r"susceptibility $\chi=KN(\langle m^2\rangle-\langle m\rangle^2)$")
    ax[0, 0].legend(fontsize=6, ncol=3, loc="upper left")
    ax[0, 1].legend(fontsize=6, ncol=3, loc="upper left")

    Ks, Bs, Zm = grid(d, "m_abs_dev")
    pc = ax[1, 0].pcolormesh(Bs, Ks, np.log10(np.maximum(Zm, 1e-12)),
                             shading="nearest", cmap="magma")
    fig.colorbar(pc, ax=ax[1, 0], label=r"$\log_{10}|\Delta m|$")
    ax[1, 0].set_xlabel(r"$B$"); ax[1, 0].set_ylabel(r"$K$")
    ax[1, 0].set_title(r"absolute error of $m$")

    Ks, Bs, Zc = grid(d, "chi_rel_dev")
    pc = ax[1, 1].pcolormesh(Bs, Ks, np.log10(np.maximum(Zc, 1e-12)),
                             shading="nearest", cmap="magma")
    fig.colorbar(pc, ax=ax[1, 1], label=r"$\log_{10}$ rel. err. $\chi$")
    ax[1, 1].set_xlabel(r"$B$"); ax[1, 1].set_ylabel(r"$K$")
    ax[1, 1].set_title(r"relative error of $\chi$")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=140)
    print("wrote", out)


def fig_firstorder(mh, uni, out):
    Ks = np.unique(mh["K"])
    fig, ax = plt.subplots(2, len(Ks), figsize=(5.4 * len(Ks), 7.0), squeeze=False)
    for c, K in enumerate(Ks):
        s = mh["K"] == K
        o = np.argsort(mh["B"][s])
        B = mh["B"][s][o]
        ax[0, c].plot(B, mh["m_exact"][s][o], "k-", lw=1.2, label="exact TM")
        ax[0, c].plot(B, mh["m"][s][o], "o", ms=4, label="MH-AMIS")
        if uni is not None:
            su = uni["K"] == K
            ou = np.argsort(uni["B"][su])
            ax[0, c].plot(uni["B"][su][ou], uni["m"][su][ou], "s", ms=3.4,
                          mfc="none", label="Uni-AMIS")
        ax[0, c].set_title(rf"$m$ across the first-order line, $K={K:.2f}$")
        ax[0, c].set_xlabel(r"$B=\beta h$"); ax[0, c].set_ylabel(r"$m$")
        ax[0, c].legend(fontsize=8)

        ax[1, c].semilogy(B, mh["ess_frac"][s][o], "o-", ms=4, label="MH-AMIS")
        if uni is not None:
            ax[1, c].semilogy(uni["B"][su][ou], uni["ess_frac"][su][ou], "s--",
                              ms=3.4, mfc="none", label="Uni-AMIS")
        ax[1, c].set_xlabel(r"$B=\beta h$"); ax[1, c].set_ylabel("ESS / N")
        ax[1, c].set_title("sampling efficiency at coexistence")
        ax[1, c].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=140)
    print("wrote", out)


def fig_dense(d, anchors, out):
    """
    Continuity check: B swept on a fine grid at three fixed K, so the reader
    can see that targets are not restricted to the coarse plotting grid. Any
    (K, B) is a legal target; the 21x21 grid elsewhere is only a heatmap
    resolution.
    """
    Kvals = np.unique(d["K"])
    fig, ax = plt.subplots(2, len(Kvals), figsize=(4.1 * len(Kvals), 6.4),
                           squeeze=False)
    for c, K in enumerate(Kvals):
        s = d["K"] == K
        o = np.argsort(d["B"][s])
        B = d["B"][s][o]
        ax[0, c].plot(B, d["m_exact"][s][o], "-", color="k", lw=1.4,
                      label="exact TM")
        ax[0, c].plot(B, d["m"][s][o], ".", ms=3, color="tab:blue",
                      label=f"MH-AMIS ({s.sum()} targets)")
        ax[0, c].set_title(rf"$m$ vs continuous $B$ at $K={K:.2f}$")
        ax[0, c].set_xlabel(r"$B=\beta h$"); ax[0, c].set_ylabel(r"$m$")
        ax[0, c].legend(fontsize=8, loc="upper left")

        ax[1, c].semilogy(B, d["rel_dev"][s][o], ".-", ms=3, lw=0.7,
                          color="tab:blue")
        if anchors is not None:
            near = anchors[np.abs(anchors[:, 0] - K) < 0.06]
            for j, bb in enumerate(near[:, 1]):
                ax[1, c].axvline(bb, color="0.7", lw=0.7, zorder=0,
                                 label="anchor" if j == 0 else None)
        ax[1, c].set_xlabel(r"$B=\beta h$")
        ax[1, c].set_ylabel(r"rel. error of $f$")
        ax[1, c].set_title("error stays flat between anchors")
        ax[1, c].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".pdf", ".png"), dpi=140)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plane", type=str, default=None)
    ap.add_argument("--dense", type=str, default=None)
    ap.add_argument("--anchors", type=str, default=None)
    ap.add_argument("--fo_mh", type=str, default=None)
    ap.add_argument("--fo_uni", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="figs")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    if a.plane:
        d = load(a.plane)
        anch = np.atleast_2d(np.loadtxt(a.anchors)) if a.anchors else None
        fig_plane(d, anch, os.path.join(a.out_dir, "fig_field_plane.pdf"))
        fig_obs(d, os.path.join(a.out_dir, "fig_field_obs.pdf"))
    if a.dense:
        dd = load(a.dense)
        anch = np.atleast_2d(np.loadtxt(a.anchors)) if a.anchors else None
        fig_dense(dd, anch, os.path.join(a.out_dir, "fig_field_dense.pdf"))
    if a.fo_mh:
        mh = load(a.fo_mh)
        uni = load(a.fo_uni) if a.fo_uni else None
        fig_firstorder(mh, uni, os.path.join(a.out_dir, "fig_field_firstorder.pdf"))


if __name__ == "__main__":
    main()
