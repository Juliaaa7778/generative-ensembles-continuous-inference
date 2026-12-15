"""
MCMC utilities for the 2D XY model, used for three purposes:

  1. sigma_E(beta) = sqrt(Var[E]), which defines the anchor-placement metric
     ds = sigma_E(beta) dbeta. For the Ising experiments this came from the
     exact Kac-Ward/Kaufman specific heat; the 2D XY model has no exact
     solution, so we estimate it by MCMC. This is itself the answer to the
     question of how the anchor rule transfers to a model without a closed-form
     solution: the rule needs only an estimate of the energy fluctuation, not an
     exact partition function.

  2. An independent reference for <E>, m^2 and Cv at arbitrary beta.

  3. A reference log Z(beta) via thermodynamic integration,
         log Z(beta) = log Z(0) - int_0^beta <E>(b) db,
     where the beta -> 0 endpoint is exact: with the first angle pinned, all
     remaining angles are uniform on [-pi, pi), so log Z(0) = (N-1) log(2 pi).

Sampling uses many independent chains updated in parallel on the GPU with
sublattice-parallel Metropolis sweeps (the two sublattices of the checkerboard
are updated alternately, which is valid because the XY interaction is
nearest-neighbour only, so sites within one sublattice are conditionally
independent).
"""

import argparse
import math
import numpy as np
import torch


def energy(a: torch.Tensor, J: float = 1.0) -> torch.Tensor:
    """[C, L, L] angles -> [C] energies, PBC."""
    return -J * (torch.cos(a - a.roll(-1, dims=2)).sum(dim=(1, 2))
                 + torch.cos(a - a.roll(-1, dims=1)).sum(dim=(1, 2)))


def _sweep(a, beta, step, masks, J=1.0):
    """One Metropolis sweep: both checkerboard sublattices, all chains at once."""
    for mask in masks:
        prop = a + (torch.rand_like(a) * 2 - 1) * step
        nb = (a.roll(-1, 2), a.roll(1, 2), a.roll(-1, 1), a.roll(1, 1))
        e_old = -J * sum(torch.cos(a - n) for n in nb)
        e_new = -J * sum(torch.cos(prop - n) for n in nb)
        accept = (torch.rand_like(a).log() < -beta * (e_new - e_old)) & mask
        a = torch.where(accept, prop, a)
    # wrap to [-pi, pi)
    return (a + math.pi) % (2 * math.pi) - math.pi


def _overrelax(a, masks, J=1.0):
    """
    Microcanonical over-relaxation: reflect each spin about its local field.

    For spin i with local field h = sum_j n_j (as a 2-vector), the energy
    -J s_i . h is invariant under reflecting s_i about the h direction, so the
    move is accepted with probability 1 and leaves E exactly unchanged. It is
    not ergodic alone, but composed with Metropolis it cuts the autocorrelation
    time of <E> substantially at essentially no cost -- which is what the
    reference needs, since its error budget is dominated by n_eff, not by
    wall-clock per sweep.
    """
    for mask in masks:
        hx = (torch.cos(a.roll(-1, 2)) + torch.cos(a.roll(1, 2))
              + torch.cos(a.roll(-1, 1)) + torch.cos(a.roll(1, 1)))
        hy = (torch.sin(a.roll(-1, 2)) + torch.sin(a.roll(1, 2))
              + torch.sin(a.roll(-1, 1)) + torch.sin(a.roll(1, 1)))
        phi = torch.atan2(hy, hx)
        a = torch.where(mask, 2.0 * phi - a, a)
    return (a + math.pi) % (2 * math.pi) - math.pi


def _masks(L, device):
    ii, jj = torch.meshgrid(torch.arange(L, device=device),
                            torch.arange(L, device=device), indexing="ij")
    even = ((ii + jj) % 2 == 0)
    return (even, ~even)


@torch.no_grad()
def run_beta(beta, L=16, chains=4096, therm=3000, meas=12000, pin_first=True,
             device="cuda:7", seed=0, J=1.0, n_blocks=20, overrelax=0):
    """
    Returns dict with E, sigma_E, Cv, m2 at a single beta.

    pin_first mirrors the generative model's gauge (x_0 = 0). Energies and
    fluctuations are gauge invariant under a global rotation, so this only
    matters for consistency of the log Z(0) constant.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    a = (torch.rand(chains, L, L, device=dev, dtype=torch.float64) * 2 - 1) * math.pi
    if pin_first:
        a[:, 0, 0] = 0.0
    masks = _masks(L, dev)
    if pin_first:
        m0, m1 = masks
        keep = torch.ones(L, L, device=dev, dtype=torch.bool)
        keep[0, 0] = False
        masks = (m0 & keep, m1 & keep)

    # target ~50% acceptance: wide moves at high T, narrow in the ordered phase
    step = float(np.clip(2.4 / math.sqrt(max(beta, 1e-3)), 0.25, 2 * math.pi))

    for _ in range(therm):
        a = _sweep(a, beta, step, masks, J)
        for _ in range(overrelax):
            a = _overrelax(a, masks, J)

    sE = torch.zeros((), device=dev, dtype=torch.float64)
    sE2 = torch.zeros((), device=dev, dtype=torch.float64)
    sM2 = torch.zeros((), device=dev, dtype=torch.float64)
    # block means for an error bar that respects autocorrelation
    blocks, block_sz, cur, cur_n = [], max(meas // n_blocks, 1), 0.0, 0
    n = 0
    for it in range(meas):
        a = _sweep(a, beta, step, masks, J)
        for _ in range(overrelax):
            a = _overrelax(a, masks, J)
        E = energy(a, J)
        mx, my = a.cos().mean((1, 2)), a.sin().mean((1, 2))
        sE += E.sum(); sE2 += (E ** 2).sum(); sM2 += (mx ** 2 + my ** 2).sum()
        n += chains
        cur += E.mean().item(); cur_n += 1
        if cur_n == block_sz:
            blocks.append(cur / cur_n); cur, cur_n = 0.0, 0

    Em = (sE / n).item()
    varE = (sE2 / n).item() - Em ** 2
    blocks = np.array(blocks)
    err_E = float(blocks.std(ddof=1) / math.sqrt(len(blocks))) if len(blocks) > 1 else float("nan")
    return dict(beta=float(beta), E=Em, E_per_site=Em / L ** 2, err_E=err_E,
                varE=varE, sigma_E=math.sqrt(max(varE, 0.0)),
                Cv_per_site=beta ** 2 * varE / L ** 2,
                m2=(sM2 / n).item(), n_samples=n, step=step)


def _integrate_logZ(betas, Es, logZ0):
    """
    log Z(beta) = log Z(0) - int_0^beta <E>(b) db, by cubic spline quadrature.

    Trapezoid was the original choice and is the dominant error in the reference:
    its O(h^2 E'') bias is ~4e-5 in relative f on a h = 0.05 grid, which is the
    same size as the deviation it is used to measure. <E>(beta) is smooth and
    sampled without gaps, so a spline antiderivative is strictly better at zero
    extra MCMC cost. Returns (logZ, quadrature_error_estimate), the error from
    Richardson comparison against the half-resolution spline.
    """
    from scipy.interpolate import CubicSpline
    from scipy.integrate import cumulative_trapezoid
    cs = CubicSpline(betas, Es)
    integ = cs.antiderivative()
    logZ = logZ0 - (integ(betas) - integ(betas[0]))

    cs2 = CubicSpline(betas[::2], Es[::2])
    i2 = cs2.antiderivative()
    coarse = logZ0 - (i2(betas) - i2(betas[0]))
    # cubic spline quadrature is O(h^4): Richardson factor 2^4 - 1 = 15
    quad_err = np.abs(logZ - coarse) / 15.0
    trap = logZ0 - cumulative_trapezoid(Es, betas, initial=0.0)
    print(f"  quadrature: spline vs trapezoid differ by up to "
          f"{np.abs(logZ - trap).max():.3e} nats in logZ "
          f"(spline self-estimated error {quad_err.max():.3e})")
    return logZ, quad_err


def place_anchors(betas, sigma_E, delta_s=1.0):
    """
    Anchors equispaced in the cumulative distance D = int sigma_E(beta) dbeta,
    i.e. the criterion |dbeta| <= 1/sigma_E(beta) of the paper.
    """
    betas = np.asarray(betas, dtype=float)
    sig = np.asarray(sigma_E, dtype=float)
    ds = 0.5 * (sig[:-1] + sig[1:]) * np.diff(betas)   # trapezoid increments
    out, acc = [betas[0]], 0.0
    for i, d in enumerate(ds):
        acc += d
        if acc >= delta_s:
            out.append(betas[i + 1])
            acc = 0.0
    if out[-1] < betas[-1] - 1e-9:
        out.append(betas[-1])
    return np.array(out), float(np.sum(ds))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=16)
    p.add_argument("--beta_min", type=float, default=0.4)
    p.add_argument("--beta_max", type=float, default=2.0)
    p.add_argument("--n_grid", type=int, default=65,
                   help="grid points over [beta_min, beta_max] for sigma_E")
    p.add_argument("--delta_s", type=float, default=1.0)
    p.add_argument("--chains", type=int, default=4096)
    p.add_argument("--therm", type=int, default=3000)
    p.add_argument("--meas", type=int, default=12000)
    p.add_argument("--device", type=str, default="cuda:7")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ti_only", action="store_true",
                   help="skip the sigma_E/anchor sweep and only do the TI "
                        "reference (anchors are already fixed for this run)")
    p.add_argument("--shard", type=int, default=0,
                   help="index of this shard of the TI grid (see --nshard)")
    p.add_argument("--nshard", type=int, default=1,
                   help="split the TI grid across N processes/GPUs; each writes "
                        "a partial file that merge_ti.py stitches together")
    p.add_argument("--blocks", type=int, default=40,
                   help="number of blocking groups for the autocorrelation-aware "
                        "error bar on <E>")
    p.add_argument("--overrelax", type=int, default=1,
                   help="microcanonical over-relaxation sub-sweeps per Metropolis "
                        "sweep; decorrelates at fixed energy, cheap variance win")
    p.add_argument("--ti_grid", type=int, default=0,
                   help="if >0, also sweep [0, beta_max] on this many points "
                        "for the thermodynamic-integration reference")
    p.add_argument("--out_prefix", type=str, default="out/xy_L16")
    args = p.parse_args()

    import os
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)

    # ---- sigma_E sweep for anchor placement ----
    if args.ti_only:
        print("--ti_only: skipping the sigma_E / anchor sweep "
              "(anchors already fixed; model is trained against them)")
    else:
        grid = np.linspace(args.beta_min, args.beta_max, args.n_grid)
        print(f"sigma_E sweep: {args.n_grid} points over "
              f"[{args.beta_min}, {args.beta_max}], L={args.L}")
        rows = []
        for b in grid:
            r = run_beta(b, L=args.L, chains=args.chains, therm=args.therm,
                         meas=args.meas, device=args.device, seed=args.seed,
                         n_blocks=args.blocks, overrelax=args.overrelax)
            rows.append(r)
            print(f"  beta={b:.4f} E/N={r['E_per_site']:+.6f} sigma_E={r['sigma_E']:8.4f} "
                  f"Cv/N={r['Cv_per_site']:.5f} m2={r['m2']:.5f}", flush=True)
        _write_sigma_and_anchors(args, grid, rows)

    # ---- thermodynamic-integration reference ----
    _ti_reference(args)


def _write_sigma_and_anchors(args, grid, rows):
    sig = np.array([r["sigma_E"] for r in rows])
    np.savetxt(f"{args.out_prefix}_sigmaE.txt",
               np.column_stack([grid, sig,
                                [r["E"] for r in rows],
                                [r["E_per_site"] for r in rows],
                                [r["err_E"] for r in rows],
                                [r["Cv_per_site"] for r in rows],
                                [r["m2"] for r in rows]]),
               header="beta sigma_E E E_per_site err_E Cv_per_site m2")

    anchors, total = place_anchors(grid, sig, args.delta_s)
    np.savetxt(f"{args.out_prefix}_anchors.txt", anchors, fmt="%.6f",
               header=f"XY anchors L={args.L} delta_s={args.delta_s} "
                      f"total_distance={total:.3f} K={len(anchors)}")
    print(f"\ntotal thermodynamic distance = {total:.3f}")
    print(f"delta_s = {args.delta_s} -> K = {len(anchors)} anchors")
    print("anchors:", np.array2string(anchors, precision=4, max_line_width=200))


def _ti_reference(args):
    if args.ti_grid > 0:
        tg_full = np.linspace(0.0, args.beta_max, args.ti_grid)
        # Shard over the grid. Each shard runs a strided subset so every shard
        # spans the whole beta range and they all take about the same wall time
        # (cost per point varies strongly with beta).
        mine = np.arange(args.ti_grid)[args.shard::args.nshard] \
            if args.nshard > 1 else np.arange(args.ti_grid)
        print(f"\nTI sweep: {args.ti_grid} points over [0, {args.beta_max}]"
              + (f"  [shard {args.shard}/{args.nshard}: {len(mine)} points]"
                 if args.nshard > 1 else ""))
        Es, err_list = [], []
        for k in mine:
            b = tg_full[k]
            if b == 0.0:
                Es.append(0.0)          # <E> = 0 at beta = 0 by symmetry
                err_list.append(0.0)
                print(f"  beta=0.0000 E=0 (exact)")
                continue
            r = run_beta(b, L=args.L, chains=args.chains, therm=args.therm,
                         meas=args.meas, device=args.device, seed=args.seed,
                         n_blocks=args.blocks, overrelax=args.overrelax)
            Es.append(r["E"])
            err_list.append(r["err_E"])
            print(f"  beta={b:.4f} E/N={r['E_per_site']:+.6f} "
                  f"err_E={r['err_E']:.2e}", flush=True)
        if args.nshard > 1:
            # Partial: just the raw <E> samples. merge_ti.py does the quadrature
            # once the full grid is present -- integrating a strided subset here
            # would silently use the wrong step size.
            pf = f"{args.out_prefix}_ti_part{args.shard:02d}.txt"
            np.savetxt(pf, np.column_stack([tg_full[mine], np.array(Es),
                                            np.array(err_list)]),
                       header="beta E err_E  (partial TI shard; run merge_ti.py)")
            print(f"\nShard {args.shard} saved -> {pf}")
            return
        Es = np.array(Es)
        errs = np.array(err_list)
        N = args.L ** 2
        logZ0 = (N - 1) * math.log(2 * math.pi)     # first angle pinned
        logZ, quad_err = _integrate_logZ(tg, Es, logZ0)
        # MCMC noise propagated through the integral. The per-beta chains are
        # independent, so the errors add in quadrature with the local quadrature
        # weight rather than coherently.
        w = np.gradient(tg)
        mc_err = np.sqrt(np.cumsum((np.nan_to_num(errs) * w) ** 2))
        f = np.where(tg > 0, -logZ / np.maximum(tg, 1e-30) / N, np.nan)
        tot = np.sqrt(quad_err ** 2 + mc_err ** 2)
        f_err = np.where(tg > 0, tot / np.maximum(tg, 1e-30) / N, np.nan)
        np.savetxt(f"{args.out_prefix}_ti_reference.txt",
                   np.column_stack([tg, Es, logZ, logZ / N, f, tot, f_err]),
                   header=f"beta E logZ logZ_per_site f_per_site err_logZ err_f  "
                          f"(logZ(0)={logZ0:.10f}, N={N}, first angle pinned, "
                          f"spline quadrature)")
        rel = np.abs(f_err / f)
        print(f"logZ(0) = {logZ0:.6f};  TI reference saved.")
        print(f"  reference uncertainty on f: median {np.nanmedian(rel):.2e}  "
              f"max {np.nanmax(rel):.2e}")
        print(f"    quadrature part max {np.max(quad_err):.3e} nats, "
              f"MCMC part max {np.max(mc_err):.3e} nats")
        print("  Report AMIS-vs-TI deviations only down to this floor; below it "
              "the comparison measures the reference.")

    print(f"\nSaved -> {args.out_prefix}_sigmaE.txt, {args.out_prefix}_anchors.txt")


if __name__ == "__main__":
    main()
