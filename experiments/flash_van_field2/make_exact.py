#!/usr/bin/env python3
"""
Precompute exact (f, m, chi) on a (K, B) grid by transfer matrix, in parallel.

At L=16 one log Z costs ~3 s and each grid node needs 5 of them (central
differences for m and chi), so a 21x21 plane is ~30 min on one core and a few
minutes across a pool. Cached to npz so the estimator scripts never recompute.
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from tm_field import observables_exact


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--boundary", type=str, default="OBC")
    ap.add_argument("--nK", type=int, default=21)
    ap.add_argument("--nB", type=int, default=21)
    ap.add_argument("--K_lo", type=float, default=0.20)
    ap.add_argument("--K_hi", type=float, default=0.70)
    ap.add_argument("--B_lo", type=float, default=-0.30)
    ap.add_argument("--B_hi", type=float, default=0.30)
    ap.add_argument("--targets_file", type=str, default=None)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=str, required=True)
    return ap.parse_args()


def one(args):
    K, B, L, bd = args
    o = observables_exact(K, B, L, bd)
    return (K, B, o["f"], o["m"], o["chi"])


def main():
    a = parse_args()
    if a.targets_file:
        tg = np.atleast_2d(np.loadtxt(a.targets_file))
        pts = [(float(k), float(b)) for k, b in tg]
    else:
        pts = [(float(k), float(b))
               for k in np.linspace(a.K_lo, a.K_hi, a.nK)
               for b in np.linspace(a.B_lo, a.B_hi, a.nB)]

    existing = {}
    if os.path.exists(a.out):
        z = np.load(a.out)
        existing = {(round(r[0], 6), round(r[1], 6)): r for r in z["rows"]}
        print(f"{len(existing)} already cached")
    todo = [p for p in pts if (round(p[0], 6), round(p[1], 6)) not in existing]
    print(f"{len(todo)} points to compute with {a.workers} workers")

    t0 = time.time()
    rows = list(existing.values())
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, (K, B, a.L, a.boundary)) for K, B in todo]
        for i, fu in enumerate(as_completed(futs)):
            rows.append(np.array(fu.result()))
            if (i + 1) % 25 == 0:
                el = time.time() - t0
                print(f"  {i+1}/{len(todo)}  {el:.0f}s  "
                      f"eta {el/(i+1)*(len(todo)-i-1):.0f}s", flush=True)

    arr = np.array(rows)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    np.savez_compressed(a.out, rows=arr, L=a.L, boundary=a.boundary)
    print(f"wrote {arr.shape[0]} exact points to {a.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
