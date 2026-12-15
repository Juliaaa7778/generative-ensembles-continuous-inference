"""Joint theta and ESS using identical pools and RNG draws to the approved ESS candidate."""
from pathlib import Path as _PortablePath  # repository-relative execution
import argparse
import ctypes
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp
import evaluate_kcm_neural_20261011 as e

JOINT = None
SEED = 20261031
GRID = np.linspace(-1., 1.5, 81)


def estimate(pool_map, s, rng, adaptive):
    if adaptive:
        initial = int(rng.integers(e.M))
        logu = np.log(rng.random(e.M))
        props = rng.integers(0, e.M, size=e.M, dtype=np.int64)
        counts = np.zeros(e.J, dtype=np.int64)
        e.LIB.dwell_counts(e.K, e.LP0, e.LQU, pool_map, props, logu,
                           initial, e.M, e.PER, e.J, -float(s), 1., counts)
        assert counts.sum() == e.M
        selected = np.concatenate([
            pool_map[j*e.PER + rng.choice(e.PER, size=int(c), replace=c > e.PER)]
            for j, c in enumerate(counts) if c])
        alpha = counts / e.M
    else:
        selected = pool_map
        alpha = np.full(e.J, 1 / e.J)
    la = np.ascontiguousarray(np.log(np.clip(alpha, 1e-300, None)))
    result = np.empty(2, dtype=np.float64)
    JOINT.selected_statistics(e.K, e.LP0, e.G, selected, la,
                              len(selected), e.J, float(s), 20., result)
    return result


def replicate(rep):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, rep + 1]))
    if rep < 0:
        pool_map = np.arange(e.M, dtype=np.int64)
    else:
        pool_map = (rng.integers(0, e.PER, size=(e.J, e.PER))
                    + np.arange(e.J)[:, None] * e.PER).reshape(-1)
    values = np.empty((len(GRID), 2, 2))
    for i, s in enumerate(GRID):
        values[i, 0] = estimate(pool_map, s, rng, True)
        values[i, 1] = estimate(pool_map, s, rng, False)
    return rep, values


def main():
    global SEED, JOINT
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-boot', type=int, default=200)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()
    SEED = a.seed
    pool = np.load(a.pool)
    e.K = np.ascontiguousarray(pool['K'], dtype=np.float64)
    e.LP0 = np.ascontiguousarray(pool['lp0'], dtype=np.float64)
    e.G = np.ascontiguousarray(pool['G'], dtype=np.float64)
    e.J = e.G.shape[1]
    e.M = len(e.K)
    e.PER = e.M // e.J
    np.testing.assert_array_equal(pool['origin'], np.repeat(np.arange(e.J), e.PER))
    e.LQU = logsumexp(e.G - np.log(e.J), axis=1)
    e.load_kernel((_PortablePath(__file__).resolve().parents[3] / "experiments") / 'flash_van_field2/field_ess_kernels.so')
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    ip = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    ll, dd = ctypes.c_int64, ctypes.c_double
    JOINT = ctypes.CDLL(str(Path(__file__).with_name('kcm_joint_statistics_20261011.so')))
    JOINT.selected_statistics.argtypes = [dp, dp, dp, ip, dp, ll, ll, dd, dd, dp]
    JOINT.selected_statistics.restype = None
    identity = np.arange(e.M, dtype=np.int64)
    for s in (-.9375, -.0625, .5):
        for adaptive in (False, True):
            direct = e.estimate(identity, s, np.random.default_rng(124), adaptive)
            fast = estimate(identity, s, np.random.default_rng(124), adaptive)
            np.testing.assert_allclose(direct, fast, atol=2e-12, rtol=2e-12)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    _, main_values = replicate(-1)
    np.savetxt(out / 'joint_main.txt', np.column_stack((GRID, main_values.reshape(len(GRID), -1))),
               header='s theta_mh ess_mh theta_uniform ess_uniform', fmt='%.16e')
    print(f'main complete {time.monotonic()-start:.1f}s', flush=True)
    draws = np.empty((a.n_boot, len(GRID), 2, 2))
    if a.n_boot:
        with mp.get_context('fork').Pool(a.workers) as procs:
            for done, (rep, values) in enumerate(procs.imap_unordered(replicate, range(a.n_boot))):
                draws[rep] = values
                if (done + 1) % 20 == 0:
                    print(f'bootstrap {done+1}/{a.n_boot}, {time.monotonic()-start:.1f}s', flush=True)
        np.savez_compressed(out / 'joint_bootstrap.npz', s=GRID, main=main_values,
                            replicates=draws, ci=np.quantile(draws, [.025, .975], axis=0))
    protocol = dict(n_boot=a.n_boot, seed=SEED, n_anchors=e.J, n_per=e.PER,
                    pool_size=e.M, mh_steps=e.M, target_points=len(GRID),
                    trained_network_fixed=True, shared_resampled_pool_across_targets=True,
                    resampling='within anchor, rerun MH, reallocate by dwell counts, adaptive denominator',
                    ci='pointwise 95% percentile, conditional on frozen trained network',
                    original_and_bootstrap_same_budget=True, plotted_curve_smoothing=False)
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print('JOINT_STATISTICS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
