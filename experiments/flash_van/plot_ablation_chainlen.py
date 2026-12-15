"""Plot: RMS-over-beta relative error of the adaptive-MIS free energy vs. the
MH chain length T used to estimate the mixture weights alpha (Reviewer y53u).

Shows the finite-T median with a [10,90]% band over 24 seeds, the T->oo
closed-form alpha* reference (asymptotic floor), and marks the knee where
accuracy saturates far below the default chain length.
"""
from pathlib import Path as _PortablePath  # repository-relative execution
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.3, "figure.dpi": 300,
    "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 0.8,
})

d = np.load(str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/ablation_chainlen/ablation_chainlen.npz'))
T, med, lo, hi, rms_inf = d["T"], d["rms_med"], d["rms_lo"], d["rms_hi"], float(d["rms_inf"])

fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.fill_between(T, lo, hi, color="tab:blue", alpha=0.20, lw=0,
                label="10-90% over seeds")
ax.loglog(T, med, "o-", color="tab:blue", ms=3.5, label="MH-AMIS (finite $T$)")
ax.axhline(rms_inf, color="crimson", ls="--", lw=1.1,
           label=r"$T\!\to\!\infty$ (closed-form $\alpha^*$)")

# default chain length used in the paper
ax.axvline(460000, color="gray", ls=":", lw=1.0)
ax.text(460000, hi.max(), " default\n $T{=}4.6\\times10^5$", fontsize=6.5,
        color="gray", va="top", ha="right")

ax.set_xlabel(r"MH chain length $T$")
ax.set_ylabel(r"RMS rel. error in $f(\beta)$")
ax.legend(frameon=False, loc="upper right", fontsize=7)
plt.tight_layout(pad=0.4)
plt.savefig("fig_ablation_chainlen.pdf", bbox_inches="tight")
plt.savefig("fig_ablation_chainlen.png", dpi=300, bbox_inches="tight")
print("saved fig_ablation_chainlen.{pdf,png}")
