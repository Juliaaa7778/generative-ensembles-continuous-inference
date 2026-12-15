import os, argparse, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="FA_L8_c0.5_t20.0")
ap.add_argument("--dir", default="results_fixed")
ap.add_argument("--ess_floor", type=float, default=50.0)
a = ap.parse_args()

d = np.loadtxt(os.path.join(a.dir, f"scgf_{a.tag}.txt"))
anc = np.loadtxt(os.path.join(a.dir, f"anchors_{a.tag}.txt"))
(s, th_ex, th_inf, th_sr, th_det, th_ad, th_bug, lo, hi,
 re_sr, re_det, re_ad, re_bug, ess_sr, ess_det, ess_ad, N_sr, N_mu) = d.T

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.2, 4.3))

ax.plot(s, th_ex, "k-", lw=2, zorder=3, label=r"exact $\theta_t(s)$")
ax.plot(s, th_inf, color="0.55", ls="--", lw=1.2, label=r"$\theta_\infty(s)$ (eig $W_s$)")
ax.plot(s, th_sr, "o", ms=4, mfc="none", color="tab:blue", label="single reference ($s{=}0$)")
ax.fill_between(s, lo, hi, color="tab:orange", alpha=.35, lw=0, zorder=4,
                label="MH-AMIS 95% bootstrap CI")
ax.plot(s, th_ad, "s", ms=4, color="tab:orange", zorder=5, label="MH-AMIS (Doob anchors)")
for x in anc:
    ax.axvline(x, color="tab:green", ls=":", lw=1, alpha=.7, zorder=1)
ax.axvline(anc[0], color="tab:green", ls=":", lw=1, alpha=.7,
           label=r"anchors, $\sqrt{t\chi}$ rule")
ax.set_xlabel("counting field $s$"); ax.set_ylabel(r"SCGF $\theta(s)$")
ax.set_title(f"({a.tag.split('_')[0]}) SCGF reconstruction — no Hamiltonian")
ax.legend(fontsize=7.2, loc="upper right", framealpha=.95); ax.grid(alpha=.25)

ins = ax.inset_axes([0.40, 0.44, 0.40, 0.30])
bad = ess_sr < a.ess_floor
ins.semilogy(s, re_sr, "-", color="tab:blue", lw=1.2)
ins.semilogy(s[bad], re_sr[bad], ".", color="0.6", ms=3)
ins.semilogy(s, re_ad, "-", color="tab:orange", lw=1.2)
ins.semilogy(s, re_bug, "-", color="tab:red", lw=1, alpha=.7)
ins.set_ylabel("rel. err", fontsize=6.5); ins.tick_params(labelsize=6)
ins.grid(alpha=.25)
ins.set_ylim(1e-6, 2e0)
ins.set_xlabel("$s$", fontsize=6.5, labelpad=0)
ins.text(.03, .07, "red: MH-$\\alpha$, no resampling (biased)", transform=ins.transAxes,
         fontsize=5.5, color="tab:red")
ins.text(.03, .80, "grey dots: ESS < 50", transform=ins.transAxes, fontsize=5.5, color="0.45")

bx.semilogy(s, ess_sr / N_sr, "o-", ms=3.5, mfc="none", color="tab:blue",
            label="single reference")
bx.semilogy(s, ess_det / N_mu, "^-", ms=3.5, color="tab:green", alpha=.75,
            label="uniform/deterministic mixture")
bx.semilogy(s, ess_ad / N_mu, "s-", ms=3.5, color="tab:orange", label="MH-AMIS")
bx.axhline(a.ess_floor / N_mu[0], color="0.6", ls="--", lw=1)
bx.text(s[1], a.ess_floor / N_mu[0] * 1.2, "ESS floor (50 samples)", fontsize=6.5, color="0.4")
for x in anc:
    bx.axvline(x, color="tab:green", ls=":", lw=1, alpha=.6)
bx.set_xlabel("counting field $s$"); bx.set_ylabel("ESS / N")
bx.set_title("Sampling efficiency"); bx.legend(fontsize=7.5, loc="lower right")
bx.grid(alpha=.25)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(a.dir, f"fig_kcm_{a.tag}.{ext}"), dpi=150)
print("wrote", os.path.join(a.dir, f"fig_kcm_{a.tag}.png"))
