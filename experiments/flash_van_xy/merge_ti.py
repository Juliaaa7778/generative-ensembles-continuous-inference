#!/usr/bin/env python
"""
Stitch sharded TI partials into one high-precision reference.

Each shard ran a strided subset of the beta grid and wrote raw <E>(beta) with
its blocking error bar. The quadrature has to happen here, on the reassembled
full grid, because the step size h is only correct once all shards are present.

Usage:
    python merge_ti.py --prefix out/xy_L16_hp --nshard 4 --beta_max 2.0
"""
import argparse
import glob
import math

import numpy as np

from xy_mcmc import _integrate_logZ


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", type=str, required=True)
    p.add_argument("--L", type=int, default=16)
    p.add_argument("--out", type=str, default=None,
                   help="defaults to <prefix>_ti_reference.txt")
    args = p.parse_args()

    parts = sorted(glob.glob(f"{args.prefix}_ti_part*.txt"))
    if not parts:
        raise SystemExit(f"no partials matching {args.prefix}_ti_part*.txt")
    print(f"merging {len(parts)} shards:")
    rows = []
    for f in parts:
        d = np.atleast_2d(np.loadtxt(f))
        print(f"  {f}: {len(d)} points, beta {d[:, 0].min():.3f}..{d[:, 0].max():.3f}")
        rows.append(d)
    d = np.vstack(rows)

    # sort by beta and check the grid is complete and uniform
    d = d[np.argsort(d[:, 0])]
    tg, Es, errs = d[:, 0], d[:, 1], d[:, 2]
    if len(np.unique(tg)) != len(tg):
        raise SystemExit("duplicate beta values across shards -- check --shard indices")
    h = np.diff(tg)
    if h.std() > 1e-9 * max(h.mean(), 1e-30):
        raise SystemExit(f"grid is not uniform (h std {h.std():.2e}); "
                         "a shard is missing")
    print(f"full grid: {len(tg)} points, h={h.mean():.5f}, "
          f"beta {tg.min():.3f}..{tg.max():.3f}")

    N = args.L ** 2
    logZ0 = (N - 1) * math.log(2 * math.pi)      # first angle pinned
    logZ, quad_err = _integrate_logZ(tg, Es, logZ0)

    # Independent chains per beta, so MCMC errors add in quadrature weighted by
    # the local quadrature weight -- not coherently.
    w = np.gradient(tg)
    mc_err = np.sqrt(np.cumsum((np.nan_to_num(errs) * w) ** 2))
    tot = np.sqrt(quad_err ** 2 + mc_err ** 2)

    f = np.where(tg > 0, -logZ / np.maximum(tg, 1e-30) / N, np.nan)
    f_err = np.where(tg > 0, tot / np.maximum(tg, 1e-30) / N, np.nan)

    out = args.out or f"{args.prefix}_ti_reference.txt"
    np.savetxt(out, np.column_stack([tg, Es, logZ, logZ / N, f, tot, f_err]),
               header=f"beta E logZ logZ_per_site f_per_site err_logZ err_f  "
                      f"(logZ(0)={logZ0:.10f}, N={N}, first angle pinned, "
                      f"spline quadrature, merged from {len(parts)} shards)")

    rel = np.abs(f_err / f)
    print(f"\nlogZ(0) = {logZ0:.6f}")
    print(f"reference uncertainty on f:  median {np.nanmedian(rel):.2e}   "
          f"max {np.nanmax(rel):.2e}")
    print(f"  quadrature part max {np.max(quad_err):.3e} nats")
    print(f"  MCMC part       max {np.max(mc_err):.3e} nats")
    print(f"  max |err_logZ|  {np.max(tot):.3e} nats")
    print(f"\nSaved -> {out}")
    if np.nanmax(rel) < 3e-7:
        print("Floor is below 3e-7: a measured 1e-6 deviation is the model, "
              "not the reference.")
    else:
        print("WARNING: floor is not yet comfortably below 1e-6; "
              "increase --meas/--chains or grid density.")


if __name__ == "__main__":
    main()
