"""
Two-panel figure for a neural-proposal run.
  left  : theta(s) reconstruction vs the exact tilted generator
  right : ESS/N, with the exact-Doob run overlaid when available
"""
import os, argparse, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--ref_dir", default="", help="exact-Doob run to overlay")
ap.add_argument("--ref_tag", default="")
ap.add_argument("--out", default="")
ap.add_argument("--ess_floor", type=float, default=50.0)
a = ap.parse_args()

d = np.loadtxt(os.path.join(a.dir, f"scgf_neural_{a.tag}.txt"))
s, th_ex, th_det, th_uni, re_det, re_uni, ess_det, ess_uni, N = d.T
anc = np.atleast_1d(np.loadtxt(os.path.join(a.dir, f"anchors_{a.tag}.txt")))
model = a.tag.split("_")[0]; Lstr = a.tag.split("_")[1]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 4.3))

ax.plot(s, th_ex, "k-", lw=2.2, zorder=3, label=r"exact $\theta_t(s)$  (sparse $e^{tW_s}$)")
ax.plot(s, th_det, "d", ms=4.6, color="tab:purple", zorder=5,
        label=f"neural proposals ({len(anc)} anchors)")
for x in anc:
    ax.axvline(x, color="tab:green", ls=":", lw=.9, alpha=.6, zorder=1)
ax.plot([], [], ls=":", color="tab:green", lw=.9, label=r"anchors, $\sqrt{t\chi}$ rule")
ax.set_xlabel("counting field $s$"); ax.set_ylabel(r"SCGF $\theta(s)$")
ax.set_title(f"1D {model} KCM, {Lstr}: learned proposals, no Hamiltonian", fontsize=10.5)
ax.legend(fontsize=7.6, loc="upper right"); ax.grid(alpha=.25)

ins = ax.inset_axes([0.44, 0.34, 0.38, 0.29])
bad = ess_det < a.ess_floor
ins.semilogy(s, re_det, "-", color="tab:purple", lw=1.3)
if bad.any():
    ins.semilogy(s[bad], re_det[bad], ".", color="0.6", ms=3)
ins.set_ylim(1e-6, 2e0); ins.tick_params(labelsize=6)
ins.set_ylabel("rel. err", fontsize=6.5); ins.set_xlabel("$s$", fontsize=6.5, labelpad=0)
ins.grid(alpha=.25)

bx.semilogy(s, ess_det / N, "d-", ms=4, color="tab:purple",
            label=f"neural ({len(anc)} anchors)")
ref_path = os.path.join(a.ref_dir, f"scgf_{a.ref_tag}.txt") if a.ref_dir else ""
if ref_path and os.path.exists(ref_path):
    # column layouts differ between the L=8 and L=16 drivers -> parse the header
    with open(ref_path) as f:
        cols = f.readline().lstrip("# ").split()
    r = np.loadtxt(ref_path)
    col = {c: r[:, i] for i, c in enumerate(cols)}
    ra = np.atleast_1d(np.loadtxt(os.path.join(a.ref_dir, f"anchors_{a.ref_tag}.txt")))
    bx.semilogy(col["s"], col["ESS_ad"] / col["Npool_multi"], "s-", ms=3.6,
                color="tab:orange", alpha=.85,
                label=f"exact-Doob ({len(ra)} anchors)")
    bx.semilogy(col["s"], col["ESS_sr"] / col["Npool_sr"], "o-", ms=3.4, mfc="none",
                color="tab:blue", alpha=.8, label="single reference")
bx.axhline(a.ess_floor / N[0], color="0.6", ls="--", lw=1)
bx.text(s[1], a.ess_floor / N[0] * 1.3, "ESS = 50 samples", fontsize=6.5, color="0.4")
for x in anc:
    bx.axvline(x, color="tab:green", ls=":", lw=.9, alpha=.55)
bx.set_xlabel("counting field $s$"); bx.set_ylabel("ESS / N")
bx.set_title(f"Sampling efficiency (N = {int(N[0])} trajectories)", fontsize=10.5)
bx.legend(fontsize=7.6, loc="lower right"); bx.grid(alpha=.25)

fig.tight_layout()
out = a.out or os.path.join(a.dir, f"fig_neural_{a.tag}")
for e in ("png", "pdf"):
    fig.savefig(f"{out}.{e}", dpi=160)
print("wrote", out + ".png")
print(f"  median rel.err {np.median(re_det):.3e}  worst {re_det.max():.3e}  "
      f"min ESS/N {(ess_det/N).min():.4f}")
