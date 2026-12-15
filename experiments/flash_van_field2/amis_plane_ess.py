#!/usr/bin/env python3
"""
MH-AMIS on the (K, B) parameter manifold.

The estimator is the paper's, unchanged. What generalises is only the target:
the unnormalised log-density of any point in the plane is a linear function of
the two cached sufficient statistics,

    log p~(s) = K * S2(s) + B * S1(s),

so every target is reachable from one cached pool with no network evaluation.

Two details that matter for correctness:

1. The MH chain runs in *sample-index* space over the whole pool, accepting on
   the ratio of auxiliary weights w~(s) = p~(s) / q_unif(s), exactly as in the
   zero-field code. A chain over anchor indices scoring anchors by their mean
   log-ratio is a different (and biased) algorithm.

2. The alpha estimated from the chain's dwell fractions is only a valid
   deterministic-mixture denominator if the *pool composition matches alpha*.
   Reweighting a balanced pool (M per anchor) with a non-uniform alpha in the
   denominator does not self-normalise away -- measured error is ~1e-2 instead
   of ~1e-5. So the pool is resampled to the alpha proportions before the
   weights are formed.

Observables reported per target, all from reweighted moments -- no numerical
differentiation anywhere:

    logZ,  f = -logZ / (K N)
    m   = <S1> / N
    chi = K * N * (<m^2> - <m>^2)          (= K Var[S1] / N)
"""

import argparse

import numpy as np
from scipy.special import logsumexp

from tm_field import observables_exact


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_path", type=str, required=True)
    ap.add_argument("--boundary", type=str, default="OBC")
    ap.add_argument("--nK", type=int, default=21)
    ap.add_argument("--nB", type=int, default=21)
    ap.add_argument("--K_lo", type=float, default=0.20)
    ap.add_argument("--K_hi", type=float, default=0.70)
    ap.add_argument("--B_lo", type=float, default=-0.30)
    ap.add_argument("--B_hi", type=float, default=0.30)
    ap.add_argument("--mh_steps", type=int, default=40000)
    ap.add_argument("--uniform_alpha", action="store_true",
                    help="Uni-AMIS ablation: fixed uniform mixture weights")
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--exact_cache", type=str, default=None)
    ap.add_argument("--targets_file", type=str, default=None,
                    help="explicit 'K B' list instead of a grid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_prefix", type=str, required=True)
    return ap.parse_args()


class Pool:
    def __init__(self, path):
        d = np.load(path)
        self.S2 = d["S2"]
        self.S1 = d["S1"]
        self.n_anchor, self.M = self.S2.shape
        self.s2 = self.S2.reshape(-1)
        self.s1 = self.S1.reshape(-1)
        self.lq = d["logq"].reshape(-1, self.n_anchor)
        self.L = int(d["L"])
        self.N = self.L * self.L
        self.anchors = np.atleast_2d(d["anchors"])
        self.n_pool = self.s2.size
        # log of the balanced-pool mixture, the auxiliary density the chain uses
        self.lq_unif = logsumexp(self.lq - np.log(self.n_anchor), axis=1)


def mh_dwell(pool, K, B, n_steps, rng):
    """
    Metropolis-Hastings over pool indices targeting w~ = p~ / q_unif, with an
    independent uniform proposal over the pool. Returns per-anchor dwell counts,
    which are the mixture weights alpha.
    """
    log_w = (K * pool.s2 + B * pool.s1) - pool.lq_unif
    props = rng.integers(0, pool.n_pool, size=n_steps)
    logu = np.log(rng.random(n_steps))
    cur = int(rng.integers(pool.n_pool))
    counts = np.zeros(pool.n_anchor, dtype=np.int64)
    M = pool.M
    for t in range(n_steps):
        p = props[t]
        d = log_w[p] - log_w[cur]
        if d >= 0.0 or logu[t] < d:
            cur = p
        counts[cur // M] += 1
    return counts


def estimate(pool, K, B, n_steps, rng, uniform=False, n_boot=0):
    if uniform:
        # Uni-AMIS: fixed uniform mixture weights. Draw the SAME number of
        # samples as the MH branch spends (n_steps) so the two estimators are
        # compared at equal sample budget, split evenly across anchors.
        alpha = np.full(pool.n_anchor, 1.0 / pool.n_anchor)
        per = max(1, n_steps // pool.n_anchor)
        sel = np.concatenate([
            k * pool.M + rng.choice(pool.M, size=per, replace=per > pool.M)
            for k in range(pool.n_anchor)])
    else:
        counts = mh_dwell(pool, K, B, n_steps, rng)
        # match the pool composition to alpha; without this the deterministic
        # mixture denominator is invalid and the estimator is biased
        sel = np.concatenate([
            k * pool.M + rng.choice(pool.M, size=counts[k], replace=counts[k] > pool.M)
            for k in range(pool.n_anchor) if counts[k] > 0])
        alpha = counts / counts.sum()

    s2, s1 = pool.s2[sel], pool.s1[sel]
    log_alpha = np.log(np.clip(alpha, 1e-300, None))
    log_qmix = logsumexp(pool.lq[sel] + log_alpha[None, :], axis=1)
    log_w = (K * s2 + B * s1) - log_qmix
    n = sel.size

    logZ = logsumexp(log_w) - np.log(n)
    lw_n = log_w - logsumexp(log_w)
    w = np.exp(lw_n)
    ess = 1.0 / np.sum(w ** 2)

    m = float(np.sum(w * s1)) / pool.N
    var_s1 = float(np.sum(w * s1 ** 2)) - (m * pool.N) ** 2
    chi = K * var_s1 / pool.N

    out = dict(K=K, B=B, logZ=logZ, f=-logZ / (K * pool.N), m=m,
               m_abs=float(np.sum(w * np.abs(s1))) / pool.N, chi=chi,
               ess_frac=ess / n, n_anchor_eff=float(1.0 / np.sum(alpha ** 2)),
               n_used=n)

    if n_boot:
        # bootstrap over pool members: resample indices, recompute logZ
        lz = np.empty(n_boot)
        ess_b = np.empty(n_boot)
        for b in range(n_boot):
            bi = rng.integers(0, n, size=n)
            lz[b] = logsumexp(log_w[bi]) - np.log(n)
            wb = np.exp(log_w[bi] - lz[b] - np.log(n))
            ess_b[b] = 1.0 / np.sum(wb ** 2) / n
        f_boot = -lz / (K * pool.N)
        out["f_boot_std"] = float(f_boot.std(ddof=1))
        out["f_boot_lo"] = float(np.quantile(f_boot, 0.025))
        out["f_boot_hi"] = float(np.quantile(f_boot, 0.975))
        out["ess_boot_lo"] = float(np.quantile(ess_b, 0.025))
        out["ess_boot_hi"] = float(np.quantile(ess_b, 0.975))
        out["_ess_boot"] = ess_b
    return out


def main():
    a = parse_args()
    pool = Pool(a.pool_path)
    rng = np.random.default_rng(a.seed)

    if a.targets_file:
        tg = np.atleast_2d(np.loadtxt(a.targets_file))
        targets = [(float(k), float(b)) for k, b in tg]
    else:
        targets = [(float(k), float(b))
                   for k in np.linspace(a.K_lo, a.K_hi, a.nK)
                   for b in np.linspace(a.B_lo, a.B_hi, a.nB)]

    exact = {}
    if a.exact_cache:
        try:
            z = np.load(a.exact_cache)
            exact = {(round(k, 6), round(b, 6)): (f, m, c)
                     for k, b, f, m, c in z["rows"]}
            print(f"loaded {len(exact)} exact reference points")
        except FileNotFoundError:
            pass

    keys = ["K", "B", "f", "f_exact", "rel_dev", "m", "m_exact", "m_abs_dev",
            "chi", "chi_exact", "chi_rel_dev", "logZ", "ess_frac",
            "n_anchor_eff", "f_boot_std", "f_boot_lo", "f_boot_hi"]
    keys += ["ess_boot_lo", "ess_boot_hi"]
    rows = []
    ess_boot_rows = []
    for i, (K, B) in enumerate(targets):
        r = estimate(pool, K, B, a.mh_steps, rng,
                     uniform=a.uniform_alpha, n_boot=a.n_boot)
        ess_boot_rows.append(r.pop("_ess_boot", np.empty(0)))
        key = (round(K, 6), round(B, 6))
        if key in exact:
            f_ex, m_ex, chi_ex = exact[key]
        else:
            o = observables_exact(K, B, pool.L, a.boundary)
            f_ex, m_ex, chi_ex = o["f"], o["m"], o["chi"]
        r["f_exact"] = f_ex
        r["rel_dev"] = abs((r["f"] - f_ex) / f_ex)
        r["m_exact"] = m_ex
        r["m_abs_dev"] = abs(r["m"] - m_ex)
        r["chi_exact"] = chi_ex
        r["chi_rel_dev"] = abs((r["chi"] - chi_ex) / chi_ex) if chi_ex != 0 else np.nan
        r.setdefault("f_boot_std", np.nan)
        r.setdefault("f_boot_lo", np.nan)
        r.setdefault("f_boot_hi", np.nan)
        r.setdefault("ess_boot_lo", np.nan)
        r.setdefault("ess_boot_hi", np.nan)
        rows.append(r)
        if (i + 1) % 20 == 0 or i + 1 == len(targets):
            d = np.array([x["rel_dev"] for x in rows])
            print(f"{i+1}/{len(targets)}  median rel dev of f {np.median(d):.2e}",
                  flush=True)

    arr = np.array([[r[k] for k in keys] for r in rows])
    np.savetxt(f"{a.out_prefix}_plane.txt", arr, header=" ".join(keys), fmt="%.10e")
    # Retain replicates so a mean over B can be formed before taking quantiles.
    # These intervals condition on the cached pool and fitted mixture weights.
    np.savez_compressed(f"{a.out_prefix}_ess_boot.npz",
                        targets=np.asarray(targets),
                        ess_boot=np.asarray(ess_boot_rows),
                        seed=a.seed, n_boot=a.n_boot)

    d = arr[:, keys.index("rel_dev")]
    e = arr[:, keys.index("ess_frac")]
    md = arr[:, keys.index("m_abs_dev")]
    print(f"\n{len(rows)} targets on the (K,B) plane   "
          f"[{'Uni-AMIS' if a.uniform_alpha else 'MH-AMIS'}]")
    print(f"  rel dev of f : med {np.median(d):.2e}  p90 {np.quantile(d,0.9):.2e}"
          f"  max {d.max():.2e}")
    print(f"  abs dev of m : med {np.median(md):.2e}  max {md.max():.2e}")
    print(f"  ESS/N        : min {e.min():.3f}  med {np.median(e):.3f}")
    print(f"  written to {a.out_prefix}_plane.txt")


if __name__ == "__main__":
    main()
