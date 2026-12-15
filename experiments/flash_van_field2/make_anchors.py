#!/usr/bin/env python3
"""
Place anchors on the (K, B) plane for the field Ising model.

Writes a two-column "K B" file that train_field.py consumes directly, plus the
cached metric field so the placement is reproducible without recomputing the
transfer matrices.
"""

import argparse
import os
import time

import numpy as np

from fisher_anchors import (metric_field, symmetric_anchors,
                            uniform_grid_anchors)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--boundary", type=str, default="OBC", choices=["OBC", "PBC"])
    ap.add_argument("--K_lo", type=float, default=0.20)
    ap.add_argument("--K_hi", type=float, default=0.70)
    ap.add_argument("--B_lo", type=float, default=-0.30)
    ap.add_argument("--B_hi", type=float, default=0.30)
    ap.add_argument("--n_anchors", type=int, default=48)
    ap.add_argument("--mesh_K", type=int, default=11,
                    help="metric mesh resolution along K")
    ap.add_argument("--mesh_B", type=int, default=9)
    ap.add_argument("--cand_K", type=int, default=51,
                    help="candidate grid for farthest-point sampling")
    ap.add_argument("--cand_B", type=int, default=41)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mode", type=str, default="fisher",
                    choices=["fisher", "uniform"])
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--metric_cache", type=str, default=None)
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    if a.mode == "uniform":
        pts = uniform_grid_anchors(a.K_lo, a.K_hi, a.B_lo, a.B_hi, a.n_anchors)
    else:
        Kg = np.linspace(a.K_lo, a.K_hi, a.mesh_K)
        Bg = np.linspace(a.B_lo, a.B_hi, a.mesh_B)
        t0 = time.time()
        if a.metric_cache and os.path.exists(a.metric_cache):
            metrics = np.load(a.metric_cache)
            print(f"metric loaded from {a.metric_cache}")
        else:
            metrics = metric_field(Kg, Bg, a.L, a.boundary,
                                   cache_path=a.metric_cache, verbose=True,
                                   n_workers=a.workers)
            print(f"metric field {time.time()-t0:.0f}s")

        pts = symmetric_anchors(a.K_lo, a.K_hi, a.B_hi, a.n_anchors,
                                Kg, Bg, metrics,
                                cand_K=a.cand_K, cand_B=(a.cand_B + 1) // 2)

    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]
    np.savetxt(a.out, pts, fmt="%.6f", header="K B")

    Kc = 0.5 * np.log(1 + np.sqrt(2))
    near = int(np.sum(np.abs(pts[:, 0] - Kc) < 0.06))
    print(f"{a.mode}: {pts.shape[0]} anchors -> {a.out}")
    print(f"  K in [{pts[:,0].min():.3f}, {pts[:,0].max():.3f}]  "
          f"B in [{pts[:,1].min():+.3f}, {pts[:,1].max():+.3f}]")
    print(f"  {near}/{pts.shape[0]} within |K-Kc|<0.06 "
          f"(uniform would give ~{pts.shape[0]*0.12/(a.K_hi-a.K_lo):.1f})")
    print(f"  {int(np.sum(pts[:,1] < 0))} at B<0, "
          f"{int(np.sum(pts[:,1] == 0))} at B=0, "
          f"{int(np.sum(pts[:,1] > 0))} at B>0")


if __name__ == "__main__":
    main()
