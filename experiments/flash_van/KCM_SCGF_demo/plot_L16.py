import os, argparse, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="FA_L16_c0.5_t20.0")
ap.add_argument("--dir", default="results_L16")
ap.add_argument("--ess_floor", type=float, default=50.0)
ap.add_argument("--out", default=None)
a = ap.parse_args()

d = np.loadtxt(os.path.join(a.dir, f"scgf_{a.tag}.txt"))
anc = np.atleast_1d(np.loadtxt(os.path.join(a.dir, f"anchors_{a.tag}.txt")))
(s, th_ex, th_inf, th_sr, th_det, th_ad, th_uni, lo, hi,
 re_sr, re_det, re_ad, re_uni, ess_sr, ess_det, ess_ad, ess_uni, N_sr, N_mu) = d.T
model = a.tag.split("_")[0]; L = a.tag.split("_")[1]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 4.4))

ax.plot(s, th_ex, "k-", lw=2.2, zorder=3, label=r"exact $\theta_t(s)$  (sparse $e^{tW_s}$)")
ax.plot(s, th_inf, color="0.55", ls="--", lw=1.2, zorder=2,
        label=r"$\theta_\infty(s)$  (leading eig $W_s$)")
ax.plot(s, th_sr, "o", ms=4.5, mfc="none", mew=1.1, color="tab:blue", zorder=4,
        label=r"single reference ($s_{\rm ref}{=}0$)")
ax.fill_between(s, lo, hi, color="tab:orange", alpha=.40, lw=0, zorder=5,
                label="95% bootstrap CI")
ax.plot(s, th_ad, "s", ms=4.5, color="tab:orange", zorder=6,
        label="MH-AMIS, finite-time Doob anchors")
for x in anc:
    ax.axvline(x, color="tab:green", ls=":", lw=1, alpha=.65, zorder=1)
ax.plot([], [], color="tab:green", ls=":", lw=1, label=r"anchors ($\sqrt{t\chi}$ rule)")
ax.set_xlabel("counting field $s$", fontsize=10)
ax.set_ylabel(r"SCGF $\theta(s)$", fontsize=10)
ax.set_title(f"1D {model} KCM, {L}: dynamical SCGF — no Hamiltonian", fontsize=10.5)
ax.legend(fontsize=7.3, loc="upper right", framealpha=.95)
ax.grid(alpha=.25)

ins = ax.inset_axes([0.40, 0.42, 0.40, 0.31])
bad = ess_sr < a.ess_floor
ins.semilogy(s, re_sr, "-", color="tab:blue", lw=1.3)
ins.semilogy(s[bad], re_sr[bad], ".", color="0.6", ms=3.2)
ins.semilogy(s, re_ad, "-", color="tab:orange", lw=1.3)
ins.set_ylim(1e-6, 2e0); ins.set_xlabel("$s$", fontsize=6.5, labelpad=0)
ins.set_ylabel("rel. err", fontsize=6.5); ins.tick_params(labelsize=6)
ins.grid(alpha=.25)
ins.text(.03, .82, "grey: ESS < 50", transform=ins.transAxes, fontsize=5.6, color="0.42")

bx.semilogy(s, ess_sr / N_sr, "o-", ms=3.6, mfc="none", color="tab:blue",
            label="single reference")
bx.semilogy(s, ess_uni / N_mu, "^-", ms=3.6, color="tab:green", alpha=.8,
            label="uniform mixture")
bx.semilogy(s, ess_ad / N_mu, "s-", ms=3.6, color="tab:orange", label="MH-AMIS")
bx.axhline(a.ess_floor / N_mu[0], color="0.6", ls="--", lw=1)
bx.text(s[1], a.ess_floor / N_mu[0] * 1.25, "ESS = 50 samples", fontsize=6.5, color="0.4")
for x in anc:
    bx.axvline(x, color="tab:green", ls=":", lw=1, alpha=.6)
bx.set_xlabel("counting field $s$", fontsize=10)
bx.set_ylabel("ESS / N", fontsize=10)
bx.set_title(f"Sampling efficiency (N = {int(N_mu[0])} trajectories)", fontsize=10.5)
bx.legend(fontsize=7.3, loc="lower right"); bx.grid(alpha=.25)

fig.tight_layout()
base = a.out or os.path.join(a.dir, f"fig_kcm_{a.tag}")
for ext in ("png", "pdf"):
    fig.savefig(f"{base}.{ext}", dpi=150)
print("wrote", base + ".png")

r = lambda x: np.median(x)
print(f"  median relerr: sr {r(re_sr):.2e} | uni {r(re_uni):.2e} | "
      f"det {r(re_det):.2e} | amis {r(re_ad):.2e}")
print(f"  worst  relerr: sr {re_sr.max():.2e} | amis {re_ad.max():.2e}")
print(f"  min ESS/N: sr {(ess_sr/N_sr).min():.5f} | uni {(ess_uni/N_mu).min():.5f} | "
      f"amis {(ess_ad/N_mu).min():.5f}")
