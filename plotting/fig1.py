"""Render the current Uni-MIS version of Figure 1 from archived tables.

Panel (a) compares normalized log partition functions for L=16 PBC.
Panel (b) uses the same quantity for L=64 OBC. The insets show relative
errors with the archived 2.5th--97.5th bootstrap percentile bands.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from style import DATA, apply_style, layout, label, inset, finish

GREEN = "#1B7837"
GRAY = "#4D4D4D"
ORANGE = "#C85A32"


def load_table(path):
    return np.loadtxt(path, skiprows=2)


def bootstrap_columns(path):
    # Columns are beta, point, exact, point error, median, low 95%, high 95%, std.
    return np.loadtxt(path, comments="#")


apply_style()
fig, (ax_a, ax_b) = layout("A")

# L=16 PBC panel from the final 400-replicate Uni-MIS rerun archive.
with np.load(DATA / "paper_final/pbc_l16_full_mis.npz") as archive:
    beta16 = archive["beta"].copy()
    f16_exact = archive["exact_f"].copy()
    f16 = archive["estimates"][:, 0].copy()
    bootstrap_lnz16 = archive["bootstrap_logz"].copy() / 256.0
lnz16, lnz16_exact = -beta16 * f16, -beta16 * f16_exact

vatd_path = DATA / "zero_field/isinglnZ.npy"
with vatd_path.open("rb") as f:
    vatd_beta = np.load(f)
    _vatd_exact_legacy = np.load(f)
    vatd_lnz = np.load(f)

ax_a.plot(beta16, lnz16_exact, color=GRAY, ls="-", lw=1.5,
          label="Exact", zorder=1)
ax_a.plot(beta16, lnz16, color=GREEN, ls="--", lw=1.3,
          label="Uni-MIS", zorder=3)
ax_a.plot(vatd_beta, vatd_lnz, color=ORANGE, ls="-.", lw=1.3,
          label="VaTD", zorder=2)
ax_a.set_xlabel(r"$\beta$", labelpad=2)
ax_a.set_ylabel(r"$\log\mathcal{Z}\,/\,N$", labelpad=2)
ax_a.set_xticks([.2, .4, .6, .8, 1.0])
ax_a.legend(loc="lower right", frameon=False, handlelength=1.5,
            borderaxespad=.35, labelspacing=.25)

# The relative-error band for Uni-MIS is read directly from the archived
# bootstrap table. The VaTD pointwise relative error is retained as before.
beta_vatd_exact = np.interp(vatd_beta, beta16, lnz16_exact)
err_vatd = np.abs((beta_vatd_exact - vatd_lnz) / beta_vatd_exact)
err16 = np.abs((lnz16_exact - lnz16) / lnz16_exact)
ins_a = inset(ax_a, [.24, .59, .41, .32])
ins_a.semilogy(vatd_beta, err_vatd, color=ORANGE, lw=1.0)
ins_a.semilogy(beta16, err16, color=GREEN, lw=1.0)
err_boot16 = np.abs((bootstrap_lnz16 - lnz16_exact[None, :]) /
                    lnz16_exact[None, :])
boot16_low, boot16_high = np.percentile(err_boot16, [2.5, 97.5], axis=0)
ins_a.fill_between(beta16, boot16_low, boot16_high,
                   color=GREEN, alpha=.22, lw=0)
ins_a.set_ylabel("Rel. Error", fontsize=7, labelpad=1)
ins_a.set_xticks([.5, 1.0])

# L=64 OBC panel from the final Uni-MIS cache, including 400 bootstrap copies.
with np.load(DATA / "paper_final/ising64_free.npz") as archive:
    original64 = archive["original"].copy()
    estimates64 = archive["estimates"].copy()
    bootstrap_f64 = archive["boot_f"].copy()
beta64, f64_exact = original64[:, 0], original64[:, 2]
f64 = estimates64[:, 0]
lnz64, lnz64_exact = -beta64 * f64, -beta64 * f64_exact
err64 = np.abs((lnz64_exact - lnz64) / lnz64_exact)
ax_b.plot(beta64, lnz64_exact, color=GRAY, ls="-", lw=1.5,
          label="Exact", zorder=1)
ax_b.plot(beta64, lnz64, color=GREEN, ls="--", lw=1.3,
          label="Uni-MIS", zorder=3)
ax_b.set_xlabel(r"$\beta$", labelpad=2)
ax_b.set_ylabel(r"$\log\mathcal{Z}\,/\,N$", labelpad=2)
ax_b.set_xticks([.2, .4, .6, .8, 1.0])

err_boot64 = np.abs((bootstrap_f64 - f64_exact[None, :]) /
                    f64_exact[None, :])
boot64_low, boot64_high = np.percentile(err_boot64, [2.5, 97.5], axis=0)
ins_b = inset(ax_b, [.20, .59, .41, .32])
ins_b.semilogy(beta64, err64, color=GREEN, lw=1.0)
ins_b.fill_between(beta64, boot64_low, boot64_high,
                   color=GREEN, alpha=.22, lw=0)
ins_b.set_ylabel("Rel. Error", fontsize=7, labelpad=1)
ins_b.set_yticks([1e-8, 1e-7, 1e-6])
ins_b.set_xticks([.25, .5, .75, 1.])
ins_b.set_ylim(3e-9, 6e-6)

# Match panel (a): place the inset at upper left and its legend at lower right.
legend_handles, legend_labels = ax_b.get_legend_handles_labels()
legend_handles.append(Line2D([], [], color=GREEN, lw=5, alpha=.22))
legend_labels.append("95% bootstrap CI")
ax_b.legend(handles=legend_handles, labels=legend_labels, loc="lower right",
            frameon=False, handlelength=1.5, borderaxespad=.35,
            labelspacing=.25)

label(ax_a, "a")
label(ax_b, "b")
finish(fig, "fig1_free_energy")
