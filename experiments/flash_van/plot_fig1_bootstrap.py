"""
Figure 1 with bootstrapped confidence envelopes on the relative-error insets.

Drop-in variant of plot_fig1.py: same two panels (a: L=16 PBC logZ/N vs VaTD;
b: L=64 OBC free energy), but the rel-error insets now shade the 95% bootstrap
band produced by bootstrap_fig1.py. Addresses reviewer zBWC's request for a
bootstrapped confidence envelope on the Fig.1 accuracy claim.
"""
from pathlib import Path as _PortablePath  # repository-relative execution
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.2, "lines.markersize": 3, "figure.dpi": 300,
    "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 0.8,
})

BOOT = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/bootstrap')
# columns: beta f_point f_exact relerr_point relerr_med lo95 hi95 f_boot_std
b16 = np.loadtxt(f"{BOOT}/bootstrap_L16_PBC.txt")
b64 = np.loadtxt(f"{BOOT}/bootstrap_L64_OBC.txt")

# ---- panel (a) data: L=16 PBC ------------------------------------------------
amis_L16 = np.loadtxt(
    str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'ising2d_original/out/L16_pbc_observables/pbc_free_energy_results.txt'),
    skiprows=2)
beta_L16, f_amis_L16, f_exact_L16 = amis_L16[:, 0], amis_L16[:, 1], amis_L16[:, 2]
logZ_amis_L16  = -beta_L16 * f_amis_L16
logZ_exact_L16 = -beta_L16 * f_exact_L16

with open(str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/isinglnZ.npy'), "rb") as fv:
    vatd_beta = np.load(fv); _ = np.load(fv); vatd_lnZ = np.load(fv)
exact_at_vatd = np.interp(vatd_beta, beta_L16, logZ_exact_L16)
err_vatd_L16  = np.abs((exact_at_vatd - vatd_lnZ) / exact_at_vatd)

# ---- panel (b) data: L=64 OBC ------------------------------------------------
amis_L64 = np.loadtxt(
    str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/free_energy_results.txt'),
    skiprows=2)
beta_L64, f_amis_L64, f_exact_L64 = amis_L64[:, 0], amis_L64[:, 1], amis_L64[:, 2]

# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.4))

# -------- Panel (a) -----------------------------------------------------------
ax1.plot(beta_L16, logZ_exact_L16, color="dimgrey", ls="-", lw=1.6, alpha=0.9,
         label="Exact", zorder=1)
ax1.plot(vatd_beta, vatd_lnZ, color="mediumseagreen", ls="-.", lw=1.3,
         label="VaTD", zorder=2)
ax1.plot(beta_L16, logZ_amis_L16, color="hotpink", ls="--", lw=1.3,
         label="MH-AMIS", zorder=3)
ax1.set_xlabel(r"$\beta$", labelpad=2)
ax1.set_ylabel(r"$\log\mathcal{Z}\,/\,N$", labelpad=2)
ax1.legend(loc="lower right", frameon=False)
ax1.text(0.04, 0.96, "(a)", transform=ax1.transAxes, fontsize=10,
         va="top", ha="left", fontweight="bold")

axins1 = ax1.inset_axes([0.22, 0.58, 0.36, 0.32])
axins1.semilogy(vatd_beta, err_vatd_L16, color="mediumseagreen", lw=1.0)
axins1.fill_between(b16[:, 0], b16[:, 5], b16[:, 6], color="hotpink",
                    alpha=0.25, lw=0, zorder=2)
axins1.semilogy(b16[:, 0], b16[:, 4], color="hotpink", lw=1.0, zorder=3)
axins1.set_ylabel("Rel. Error", fontsize=7, labelpad=1)
axins1.tick_params(axis="both", which="major", labelsize=6, pad=1)
axins1.tick_params(axis="both", which="minor", labelsize=6)

# -------- Panel (b) -----------------------------------------------------------
ax2.plot(beta_L64, f_exact_L64, color="black", ls="--", lw=1.3,
         label="Exact", zorder=2)
ax2.plot(beta_L64, f_amis_L64, color="tab:blue", ls="-", lw=1.3, alpha=0.85,
         label="MH-AMIS", zorder=3)
ax2.set_xlabel(r"$\beta$", labelpad=2)
ax2.set_ylabel(r"$f(\beta)$", labelpad=2)
ax2.legend(loc="upper right", frameon=False, bbox_to_anchor=(0.98, 0.96))
ax2.text(0.04, 0.96, "(b)", transform=ax2.transAxes, fontsize=10,
         va="top", ha="left", fontweight="bold")

axins2 = ax2.inset_axes([0.46, 0.18, 0.50, 0.40])
axins2.fill_between(b64[:, 0], b64[:, 5], b64[:, 6], color="red",
                    alpha=0.22, lw=0, zorder=2)
axins2.semilogy(b64[:, 0], b64[:, 4], color="red", lw=1.0, zorder=3)
axins2.set_ylabel("Rel. Error", fontsize=7, labelpad=1)
axins2.tick_params(axis="both", which="major", labelsize=6, pad=1)

plt.tight_layout(pad=0.4, w_pad=1.2)
plt.savefig("fig1_precision_bootstrap.pdf", bbox_inches="tight")
plt.savefig("fig1_precision_bootstrap.png", dpi=300, bbox_inches="tight")
plt.close()
print("saved fig1_precision_bootstrap.{pdf,png}")
