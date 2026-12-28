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

# L=16 PBC panel, in log Z / N units already represented by -beta*f.
pbc = load_table(DATA / "zero_field/L16_pbc/pbc_free_energy_results.txt")
beta16, f16, f16_exact = pbc[:, 0], pbc[:, 1], pbc[:, 2]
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
boot16 = bootstrap_columns(DATA / "zero_field/bootstrap/bootstrap_L16_PBC.txt")
ins_a.fill_between(boot16[:, 0], boot16[:, 5], boot16[:, 6],
                   color=GREEN, alpha=.22, lw=0)
ins_a.set_ylabel("Rel. Error", fontsize=7, labelpad=1)
ins_a.set_xticks([.5, 1.0])

# L=64 OBC panel, transformed consistently from f(beta) to log Z / N.
obc = load_table(DATA / "zero_field/L64_observables_2/free_energy_results.txt")
beta64, f64, f64_exact = obc[:, 0], obc[:, 1], obc[:, 2]
lnz64, lnz64_exact = -beta64 * f64, -beta64 * f64_exact
err64 = np.abs((lnz64_exact - lnz64) / lnz64_exact)
ax_b.plot(beta64, lnz64_exact, color=GRAY, ls="-", lw=1.5,
          label="Exact", zorder=1)
ax_b.plot(beta64, lnz64, color=GREEN, ls="--", lw=1.3,
          label="Uni-MIS", zorder=3)
ax_b.set_xlabel(r"$\beta$", labelpad=2)
ax_b.set_ylabel(r"$\log\mathcal{Z}\,/\,N$", labelpad=2)
ax_b.set_xticks([.2, .4, .6, .8, 1.0])

boot64 = bootstrap_columns(DATA / "zero_field/bootstrap/bootstrap_L64_OBC.txt")
ins_b = inset(ax_b, [.20, .59, .41, .32])
ins_b.semilogy(beta64, err64, color=GREEN, lw=1.0)
ins_b.fill_between(boot64[:, 0], boot64[:, 5], boot64[:, 6],
                   color=GREEN, alpha=.22, lw=0)
ins_b.set_ylabel("Rel. Error", fontsize=7, labelpad=1)
ins_b.set_yticks([1e-8, 1e-7, 1e-6])
ins_b.set_xticks([.25, .5, .75, 1.])
ins_b.set_ylim(1e-9, 2e-5)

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
