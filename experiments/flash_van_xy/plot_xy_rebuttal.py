"""
Figures for the 2D XY rebuttal experiment (L=16, PBC, 20 anchors).

IMPORTANT framing correction, read before using these figures.

VaTD is NOT a one-model-per-temperature method. That is what VaTD criticises
about the work *before* it: their Eq. (6) draws beta ~ U and trains a single
model over the whole continuous range beta in [0.4, 2.0], the same range we
use. They also state the XY model works up to 258 x 258. So neither "one run
vs N runs" nor "cannot reach large L" is a valid advantage against VaTD on XY.
Any such claim has to go.

What IS a valid comparison: VaTD's XY quality metric is the spread of the
per-sample free-energy estimator (their text: "a perfectly trained model would
produce uniform free energy estimates regardless of x"). That is exactly the
quantity our trainer reports as relSTD (train_xy.py evaluate_vfe: draw from the
model at that beta, take std of (E + log q / beta) / N). Same protocol, same
normalisation, same lattice, same beta window -> directly comparable.

  ours at the 20 anchors : 5.7e-05 .. 2.5e-04  (median 1.5e-04)
  VaTD reported          : 2e-03   .. 4e-03
  -> 8x to 70x better, ~20x at the median.

The second valid comparison is Ising, where VaTD's own published numerical
data is on disk (out/isinglnZ.npy in the paper repo: beta, their exact, their
estimate) and there is an exact solution, so no reference noise. Median
relative error 2.25e-03 for VaTD vs 2.04e-06 for MH-AMIS over the overlapping
window beta in [0.5, 1.0].

Curves come from files already on disk:
  out/xy_L16_main/amis_continuous.txt         100 continuous targets
  out/xy_L16_main/amis_vs_ti.txt              deviation vs the TI reference
  out/xy_L16_main/amis_at_anchors.txt         AMIS at the anchors
  out/xy_L16_main/XY_L16_PBC_seed11_vfe.txt   variational relSTD (VaTD metric)
  out/xy_L16_sigmaE.txt                       sigma_E sweep for anchor placement
  ~/flash_van/out/isinglnZ.npy                VaTD's own Ising data
  ~/VAN_multitemp_AMIS/out/L16_pbc_observables/pbc_free_energy_results.txt
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/xy_L16_main"
VATD_LO, VATD_HI = 2e-3, 4e-3          # range VaTD reports for XY relSTD
VATD_BLO, VATD_BHI = 0.5, 1.5          # window they report it over
TI_REF = "out/hp/xy_L16_hp_ti_reference.txt"   # high-precision reference
# The reference now carries a per-beta err_f column (quadrature + MCMC, added in
# quadrature), so the band below is measured rather than the old flat 1e-4 guess.

HOME = os.path.expanduser("~")
VATD_ISING = f"{HOME}/flash_van/out/isinglnZ.npy"
OURS_ISING = (f"{HOME}/VAN_multitemp_AMIS/out/L16_pbc_observables/"
              "pbc_free_energy_results.txt")

cont = np.loadtxt(f"{OUT}/amis_continuous.txt")
beta, f, relstd, ess = cont[:, 0], cont[:, 1], cont[:, 3], cont[:, 5]
boot_std = cont[:, 11]

vti = np.loadtxt(f"{OUT}/amis_vs_ti.txt")
anc = np.loadtxt(f"{OUT}/amis_at_anchors.txt")
vfe = np.loadtxt(f"{OUT}/XY_L16_PBC_seed11_vfe.txt")   # beta f STD relSTD
sig = np.loadtxt("out/xy_L16_sigmaE.txt")

# reference's own uncertainty on f, interpolated onto the AMIS target grid
_ref = np.loadtxt(TI_REF)
_m = np.isfinite(_ref[:, 6])
ref_err = np.interp(vti[:, 0], _ref[_m, 0], _ref[_m, 6])

plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
    "legend.fontsize": 10, "figure.dpi": 130, "savefig.dpi": 200,
    "axes.grid": True, "grid.alpha": 0.25,
})
C_OURS, C_VATD, C_ANC = "#1f5fa8", "#b03030", "#e08a00"


# ---------------------------------------------------------------- figure 1
# The head-to-head on VaTD's OWN metric, same lattice and same beta window.
fig, ax = plt.subplots(figsize=(8.2, 5.2))
ax.fill_between([VATD_BLO, VATD_BHI], VATD_LO, VATD_HI, color=C_VATD,
                alpha=0.30, lw=0, zorder=1,
                label=r"VaTD reported, XY $L=16$, $\beta\in[0.5,1.5]$")
ax.axhspan(VATD_LO, VATD_HI, color=C_VATD, alpha=0.10, lw=0, zorder=0)
ax.plot(vfe[:, 0], vfe[:, 3], "o-", color=C_OURS, lw=2.0, ms=6, mec="k",
        mew=0.6, zorder=4, label="MH-AMIS model at the 20 anchors")
ax.annotate(r"$\approx 20\times$ lower" "\n(8x worst case, 70x best)",
            xy=(1.15, 1.7e-4), xytext=(1.25, 6.0e-4),
            arrowprops=dict(arrowstyle="->", color="0.25", lw=1.3),
            fontsize=11, color="0.15")
ax.set_xlabel(r"$\beta$")
ax.set_ylabel(r"relative STD of the per-sample $f$ estimator")
ax.set_yscale("log")
ax.set_xlim(beta.min(), beta.max())
ax.set_ylim(3e-5, 8e-3)
ax.set_title(r"2D XY, $L=16$, PBC: VaTD's own quality metric")
ax.legend(loc="lower right", framealpha=0.95)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_xy_1_relstd.png")
plt.close(fig)


# ---------------------------------------------------------------- figure 2
# Ising cross-check, where VaTD's own numbers are on disk and there is an
# exact solution -- so this panel has no reference noise at all.
if os.path.exists(VATD_ISING) and os.path.exists(OURS_ISING):
    with open(VATD_ISING, "rb") as fh:
        vb = np.load(fh)
        vex = np.load(fh)
        vest = np.load(fh)
    vrel = np.abs((vest - vex) / vex)
    ours = np.loadtxt(OURS_ISING, skiprows=2)
    ob, orel = ours[:, 0], ours[:, 3]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(vb, vrel, "-", color=C_VATD, lw=2.0,
            label="VaTD (their published data, their exact reference)")
    ax.plot(ob, orel, "-", color=C_OURS, lw=2.2, label="MH-AMIS")
    ax.axvspan(0.5, 1.0, color="0.5", alpha=0.10, lw=0,
               label="overlapping window used for the quoted ratio")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"relative error of $f$ vs the exact solution")
    ax.set_xlim(0.1, 1.0)
    ax.set_title(r"2D Ising, $L=16$, PBC: both methods against the exact solution")
    ax.legend(loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_xy_2_ising_headtohead.png")
    plt.close(fig)

    w, vw = (ob >= 0.5) & (ob <= 1.0), (vb >= 0.5) & (vb <= 1.0)
    ISING_MSG = (f"  Ising [0.5,1.0]: ours med {np.median(orel[w]):.2e} "
                 f"max {orel[w].max():.2e} | VaTD med {np.median(vrel[vw]):.2e} "
                 f"max {vrel[vw].max():.2e} | median gain "
                 f"{np.median(vrel[vw])/np.median(orel[w]):.0f}x")
else:
    ISING_MSG = "  Ising head-to-head skipped (VaTD/AMIS data files not found)"


# ---------------------------------------------------------------- figure 3
# Absolute corroboration against an independent reference, with the
# reference's own error band drawn so the comparison is not overclaimed.
fig, (a0, a1) = plt.subplots(2, 1, figsize=(8.2, 6.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.5, 1]))
a0.plot(vti[:, 0], vti[:, 2], "-", color="0.35", lw=3.0, alpha=0.55,
        label="independent MCMC + thermodynamic integration")
a0.plot(vti[:, 0], vti[:, 1], "--", color=C_OURS, lw=1.9, label="MH-AMIS")
a0.set_ylabel(r"$f$ per site")
a0.set_title(r"2D XY, $L=16$: absolute free energy vs an independent reference")
a0.legend(loc="upper right", framealpha=0.95)

a1.fill_between(vti[:, 0], 0, ref_err, color="0.5", alpha=0.22, lw=0,
                label=r"TI reference own error ($\sim3\times10^{-7}$)")
a1.plot(vti[:, 0], vti[:, 3], "-", color=C_OURS, lw=1.9,
        label="|deviation| MH-AMIS vs TI")
a1.plot(vti[:, 0], boot_std, ":", color="0.25", lw=1.6,
        label="MH-AMIS bootstrap stat. error")
a1.plot(anc[:, 0], np.interp(anc[:, 0], vti[:, 0], vti[:, 3]), "o",
        color=C_ANC, ms=5, mec="k", mew=0.5, label="anchors")
a1.set_yscale("log")
a1.set_xlabel(r"$\beta$")
a1.set_ylabel("relative deviation")
a1.set_xlim(beta.min(), beta.max())
a1.legend(loc="upper right", framealpha=0.95)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_xy_3_vs_ti.png")
plt.close(fig)


# ---------------------------------------------------------------- figure 4
# Why it works away from the anchors: the pool stays informative everywhere,
# and the anchor rule put the anchors where sigma_E peaks.
fig, (a0, a1) = plt.subplots(2, 1, figsize=(8.2, 6.6), sharex=True)
a0.plot(sig[:, 0], sig[:, 1], "-", color="0.35", lw=2.0,
        label=r"$\sigma_E(\beta)$ from MCMC sweep")
for k, b in enumerate(anc[:, 0]):
    a0.axvline(b, color=C_ANC, lw=1.0, alpha=0.75,
               label="anchors (equidistant in $\\int\\sigma_E d\\beta$)" if k == 0 else None)
a0.set_ylabel(r"$\sigma_E$")
a0.set_title("Anchor placement rule and mixture quality")
a0.legend(loc="upper right", framealpha=0.95)

a1.plot(beta, ess, "-", color=C_OURS, lw=2.0, label="AMIS mixture ESS / N")
a1.plot(anc[:, 0], anc[:, 3], "o", color=C_ANC, ms=5, mec="k", mew=0.5,
        label="at anchors")
a1.axhline(ess.min(), color="0.4", ls=":", lw=1.4,
           label=f"minimum over interval = {ess.min():.3f}")
a1.set_ylim(0, 1.0)
a1.set_xlabel(r"$\beta$")
a1.set_ylabel("ESS / N")
a1.set_xlim(beta.min(), beta.max())
a1.legend(loc="lower right", framealpha=0.95)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_xy_4_ess_anchors.png")
plt.close(fig)


# ---------------------------------------------------------------- figure 5
# Continuous reconstruction: 100 targets from 20 anchors, with the bootstrap
# uncertainty on the estimate (which is what a confidence interval means).
fig, ax = plt.subplots(figsize=(8.2, 5.0))
rel_boot = boot_std / np.abs(f)
ax.plot(beta, relstd, "-", color=C_OURS, lw=2.2,
        label="per-sample spread of the AMIS mixture (100 targets)")
ax.plot(vfe[:, 0], vfe[:, 3], "o", color=C_ANC, ms=6, mec="k", mew=0.6,
        label="per-sample spread at the anchors (model itself)")
ax.plot(beta, rel_boot, "-", color="#2e8b57", lw=2.2,
        label="500-resample bootstrap uncertainty on the estimate")
ax.axhspan(VATD_LO, VATD_HI, color=C_VATD, alpha=0.13, lw=0,
           label="VaTD reported range")
ax.set_yscale("log")
ax.set_xlabel(r"$\beta$")
ax.set_ylabel("relative uncertainty")
ax.set_xlim(beta.min(), beta.max())
ax.set_title("Continuous reconstruction from 20 anchors, and its error bars")
ax.legend(loc="center right", framealpha=0.93, fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_xy_5_bootstrap.png")
plt.close(fig)


# ---------------------------------------------------------------- numbers
wv = (vfe[:, 0] >= VATD_BLO) & (vfe[:, 0] <= VATD_BHI)
w = (beta >= VATD_BLO) & (beta <= VATD_BHI)
print("figures written to", OUT)
print("VaTD metric (per-sample relSTD), our model at the anchors:")
print(f"  all 20 anchors  : min {vfe[:,3].min():.2e} med {np.median(vfe[:,3]):.2e} max {vfe[:,3].max():.2e}")
print(f"  in [0.5,1.5]    : min {vfe[wv,3].min():.2e} med {np.median(vfe[wv,3]):.2e} max {vfe[wv,3].max():.2e}")
print(f"  VaTD reported   : {VATD_LO:.0e} - {VATD_HI:.0e}")
print(f"  gain            : {VATD_HI/vfe[:,3].min():.0f}x best, "
      f"{VATD_LO/vfe[:,3].max():.1f}x worst, "
      f"{3e-3/np.median(vfe[:,3]):.0f}x median")
print(ISING_MSG)
print("AMIS continuous reconstruction (100 targets from 20 anchors):")
print(f"  mixture per-sample spread: med {np.median(relstd[w]):.2e} max {relstd.max():.2e}")
print(f"  bootstrap on the estimate: med {np.median(rel_boot):.2e} max {rel_boot.max():.2e}")
print(f"  dev vs TI: med {np.median(vti[:,3]):.2e} max {vti[:,3].max():.2e}"
      f"  (TI floor med {np.median(ref_err):.2e} max {ref_err.max():.2e})")
print(f"  ESS/N: min {ess.min():.3f} med {np.median(ess):.3f}")
