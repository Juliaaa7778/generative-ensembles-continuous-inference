"""
Figure for the 3D Ising + external field experiment.

The field run sweeps a 2D parameter family (beta, B), so the panels are surfaces
and slices rather than the single-variable curves of the zero-field figure:
  (a) reconstructed free energy over the (beta, B) plane, exact as contours
  (b) relative error of MH-AMIS on that plane, anchors overlaid
  (c) magnetization vs B at several beta -- the physical field response
  (d) ESS advantage over the uniform mixture, averaged over B
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BETA_C_3D = 0.221654


def grid(rows, key, nb, nf):
    return np.array([r[key] for r in rows]).reshape(nb, nf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amis", type=str, default="out/amis_L4_field2d.json")
    ap.add_argument("--out", type=str, default="fig_ising3d_field.pdf")
    a = ap.parse_args()

    d = json.load(open(a.amis))
    rows = d["rows"]
    betas = np.array(d["betas"])
    fields = np.array(d["fields"])
    nb, nf = len(betas), len(fields)
    # a partial sweep only has whole columns; trim the beta axis to what exists
    n_done = d.get("n_beta_done", nb)
    if n_done < nb:
        print(f"[partial] {n_done}/{nb} beta columns present; plotting those")
        betas = betas[:n_done]
        nb = n_done
        rows = rows[:nb * nf]
    aK = np.array(d["anchors_K"])
    aB = np.array(d["anchors_B"])

    f_mh = grid(rows, "f_mh", nb, nf)
    f_ex = grid(rows, "f_exact", nb, nf)
    e_mh = grid(rows, "relerr_mh", nb, nf)
    e_un = grid(rows, "relerr_uni", nb, nf)
    m_mh = grid(rows, "m_mh", nb, nf)
    ess_mh = grid(rows, "ess_mh", nb, nf)
    ess_un = grid(rows, "ess_uni", nb, nf)

    # bootstrap CIs are optional: older result files predate them
    has_ci = "f_mh_lo" in rows[0]
    if has_ci:
        f_lo = grid(rows, "f_mh_lo", nb, nf)
        f_hi = grid(rows, "f_mh_hi", nb, nf)
        m_lo = grid(rows, "m_mh_lo", nb, nf)
        m_hi = grid(rows, "m_mh_hi", nb, nf)
        ess_lo = grid(rows, "ess_mh_lo", nb, nf)
        ess_hi = grid(rows, "ess_mh_hi", nb, nf)
        # noise floor on f, in the same relative units as panel (b)
        half_rel = (f_hi - f_lo) / 2 / np.abs(f_ex)

    BB, FF = np.meshgrid(betas, fields, indexing="ij")
    fig, ax = plt.subplots(1, 4, figsize=(18.5, 3.9))

    # (a) free energy surface: MH-AMIS as color, exact as overlaid contours
    pc = ax[0].pcolormesh(BB, FF, f_mh, shading="auto", cmap="viridis")
    cs = ax[0].contour(BB, FF, f_ex, levels=9, colors="w", linewidths=0.8)
    ax[0].clabel(cs, inline=True, fontsize=5.5, fmt="%.2f")
    fig.colorbar(pc, ax=ax[0], label=r"$f(\beta,B)$")
    ax[0].set_xlabel(r"$\beta$")
    ax[0].set_ylabel(r"$B$")
    ax[0].set_title(f"(a) 3D Ising + field, $L={d['L']}$, $N={d['N']}$\n"
                    "color = MH-AMIS, contours = exact")

    # (b) relative error over the plane
    pc = ax[1].pcolormesh(BB, FF, np.log10(e_mh), shading="auto", cmap="magma")
    fig.colorbar(pc, ax=ax[1], label=r"$\log_{10}$ rel. err")
    ax[1].plot(aK, aB, "o", ms=4, mfc="none", mec="cyan", mew=1.1,
               label="anchors")
    ax[1].axvline(BETA_C_3D, color="w", ls=":", lw=1)
    ax[1].set_xlabel(r"$\beta$")
    ax[1].set_ylabel(r"$B$")
    sub = (f"median {np.median(e_mh):.1e}, max {e_mh.max():.1e}")
    if has_ci:
        sub += f"\n95% CI half-width (median) {np.median(half_rel):.1e}"
    ax[1].set_title("(b) MH-AMIS relative error\n" + sub)
    ax[1].legend(frameon=True, fontsize=7, loc="upper left", framealpha=0.85)

    # (c) magnetization vs field at several beta
    sel = [0, nb // 4, nb // 2, 3 * nb // 4, nb - 1]
    cmap = plt.get_cmap("coolwarm")
    for i, bi in enumerate(sel):
        col = cmap(i / max(len(sel) - 1, 1))
        if has_ci:
            ax[2].errorbar(fields, m_mh[bi],
                           yerr=[m_mh[bi] - m_lo[bi], m_hi[bi] - m_mh[bi]],
                           fmt="-o", ms=3, lw=1.3, color=col, ecolor=col,
                           elinewidth=0.9, capsize=1.6,
                           label=rf"$\beta={betas[bi]:.3f}$")
        else:
            ax[2].plot(fields, m_mh[bi], "-o", ms=3, lw=1.3, color=col,
                       label=rf"$\beta={betas[bi]:.3f}$")
    ax[2].axhline(0, color="gray", lw=0.7, ls=":")
    ax[2].axvline(0, color="gray", lw=0.7, ls=":")
    ax[2].set_xlabel(r"$B$")
    ax[2].set_ylabel(r"$m$")
    ax[2].set_title("(c) Field response (MH-AMIS)")
    ax[2].legend(frameon=False, fontsize=7)

    # (d) ESS averaged over the field direction
    ax[3].plot(betas, ess_mh.mean(1), "-", color="crimson", lw=1.7,
               label="MH-AMIS")
    ax[3].fill_between(betas, ess_mh.min(1), ess_mh.max(1),
                       color="crimson", alpha=0.15)
    if has_ci:
        # spread over B (above) and bootstrap uncertainty on the B-mean are
        # different quantities; draw the latter as a darker inner band
        ax[3].fill_between(betas, ess_lo.mean(1), ess_hi.mean(1),
                           color="crimson", alpha=0.42, lw=0,
                           label="95% CI on mean")
    ax[3].plot(betas, ess_un.mean(1), "-", color="steelblue", lw=1.7,
               label="Uniform mixture")
    ax[3].fill_between(betas, ess_un.min(1), ess_un.max(1),
                       color="steelblue", alpha=0.15)
    ax[3].set_xlabel(r"$\beta$")
    ax[3].set_ylabel("ESS / N")
    ax[3].set_ylim(0, 1)
    ax[3].set_title("(d) Sampling efficiency\n(mean over $B$, band = min-max)")
    ax[3].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(a.out.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
    print(f"-> {a.out}")
    print(f"MH-AMIS  rel.err median {np.median(e_mh):.3e}  max {e_mh.max():.3e}")
    print(f"Uniform  rel.err median {np.median(e_un):.3e}  max {e_un.max():.3e}")
    print(f"ESS/N    MH {ess_mh.mean():.3f}  uniform {ess_un.mean():.3f}  "
          f"(ratio {ess_mh.mean() / ess_un.mean():.2f}x)")
    print(f"m sign check: m(B<0) max {m_mh[:, fields < 0].max():+.4f}, "
          f"m(B>0) min {m_mh[:, fields > 0].min():+.4f}")


if __name__ == "__main__":
    main()
