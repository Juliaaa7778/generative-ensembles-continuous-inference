"""
Ablation: accuracy of the adaptive-MIS free-energy estimate vs. the MH chain
length T used to estimate the mixture weights alpha_k(beta).

Reviewer y53u: the convergence theorems are stated as the MH chain length -> oo;
how accurate is the estimator at *finite* chain length?

Theory recap (see rebuttal text):
  * The chain is an independence-proposal MH sampler over the cached pool with
    target proportional to  w_i = exp(-beta E_i - log q_mix^uniform_i),
    proposal uniform. Its stationary law over pool indices is ∝ w_i, so the
    block fractions converge to
        alpha_k*  =  (sum_{i in block k} w_i) / (sum_i w_i)        (T -> oo).
  * The balance-heuristic MIS free-energy estimator is asymptotically unbiased
    for ANY fixed positive alpha (pool-size limit); alpha only controls variance.
  * Hence finite T injects Monte-Carlo noise into alpha_hat (=> variance in f),
    plus an O(1/T) second-order bias through the nonlinearity of log Z_hat in
    alpha, plus a possible first-order effect only at tiny T if a block gets
    zero counts and drops out of the mixture.
  => Prediction: rel-error(T) = a floor (finite pool + exact ref) + a decaying
     MC term; there is a knee beyond which accuracy saturates well below the
     default T.

This script sweeps T on a geometric grid, runs S independent seeds per T (via a
single long chain per beta, vectorised over seeds, snapshotting cumulative block
counts at every checkpoint), and compares the resulting f(beta) against the exact
Kac-Ward reference. It also plots the T->oo closed-form alpha* as the asymptotic
reference. No retraining; reads the cached pool only.
"""
from pathlib import Path as _PortablePath  # repository-relative execution
import os
import numpy as np
from scipy.special import logsumexp

RNG_SEED   = 20260724
N_SEEDS    = 24
CHECKPOINTS = np.array([50, 100, 200, 500, 1000, 2000, 5000,
                        10000, 30000, 100000, 180000], dtype=np.int64)
POOL = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'ising2d_original/out/L16_pbc_observables/sample_pool_pbc.npz')
EXACT_TXT = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'ising2d_original/out/L16_pbc_observables/pbc_free_energy_results.txt')
L = 16
OUT_DIR = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/ablation_chainlen')
os.makedirs(OUT_DIR, exist_ok=True)
def estimator_f(LP, E, beta, alpha, spb, K):
    """Adaptive-MIS free energy per site at fixed alpha (expectation form).

    log Z_hat = log( sum_k alpha_k * mean_{i in block k} w_i ) + shift,
    w_i = exp(-beta E_i - log q_mix_i),  log q_mix_i = logsumexp_k(LP + log alpha).
    Blocks with alpha_k == 0 are dropped from the mixture (matches the code, where
    a zero-count block contributes no samples).
    """
    la = np.full(K, -np.inf)
    nz = alpha > 0
    la[nz] = np.log(alpha[nz])
    log_qmix = logsumexp(LP + la[None, :], axis=1)     # (N,)
    log_w    = -beta * E - log_qmix                    # (N,)
    c        = log_w.max()
    w        = np.exp(log_w - c).reshape(K, spb)       # (K, spb)
    mean_k   = w.mean(axis=1)                           # (K,)
    logZ     = np.log((alpha * mean_k).sum()) + c
    return -logZ / (beta * L * L)


def run_chain_snapshots(log_w_uni, spb, K, rng):
    """One independence-MH chain, vectorised over N_SEEDS, target ∝ exp(log_w_uni).
    Returns cumulative block counts at each checkpoint: (n_ckpt, N_SEEDS, K)."""
    N = log_w_uni.shape[0]
    cur = rng.integers(0, N, size=N_SEEDS)
    counts = np.zeros((N_SEEDS, K), dtype=np.int64)
    snaps  = np.empty((len(CHECKPOINTS), N_SEEDS, K), dtype=np.int64)
    ci, Tmax = 0, int(CHECKPOINTS[-1])
    seed_ar = np.arange(N_SEEDS)
    for step in range(1, Tmax + 1):
        prop = rng.integers(0, N, size=N_SEEDS)
        acc  = (log_w_uni[prop] - log_w_uni[cur]) >= np.log(rng.random(N_SEEDS))
        cur  = np.where(acc, prop, cur)
        counts[seed_ar, np.minimum(cur // spb, K - 1)] += 1
        if ci < len(CHECKPOINTS) and step == CHECKPOINTS[ci]:
            snaps[ci] = counts
            ci += 1
    return snaps


def main():
    rng = np.random.default_rng(RNG_SEED)
    d  = np.load(POOL, allow_pickle=True)
    E  = d["energies"].astype(np.float64)
    LP = d["log_probs_matrix"].astype(np.float64)
    N, K = LP.shape
    spb = N // K
    ref = np.loadtxt(EXACT_TXT, skiprows=2)
    tb_all, f_exact_all = ref[:, 0], ref[:, 2]
    # 12 target betas spanning the range, incl. the critical region
    idx = np.linspace(0, len(tb_all) - 1, 12).round().astype(int)
    tb, f_exact = tb_all[idx], f_exact_all[idx]
    print(f"[ablation] N={N} K={K} spb={spb} | {len(tb)} betas | "
          f"{N_SEEDS} seeds | T grid {list(CHECKPOINTS)}")

    log_qmix_uni = logsumexp(LP - np.log(K), axis=1)

    # rel-error tensor: (n_beta, n_ckpt, n_seed) + closed-form (T->oo) per beta
    relerr = np.empty((len(tb), len(CHECKPOINTS), N_SEEDS))
    relerr_inf = np.empty(len(tb))
    for bi, (beta, fex) in enumerate(zip(tb, f_exact)):
        log_w_uni = -beta * E - log_qmix_uni
        # closed-form alpha* (T->oo)
        wu = np.exp(log_w_uni - log_w_uni.max())
        a_inf = wu.reshape(K, spb).sum(axis=1); a_inf /= a_inf.sum()
        relerr_inf[bi] = abs((fex - estimator_f(LP, E, beta, a_inf, spb, K)) / fex)
        # finite-T chains
        snaps = run_chain_snapshots(log_w_uni, spb, K, rng)     # (ckpt, seed, K)
        for ti in range(len(CHECKPOINTS)):
            for s in range(N_SEEDS):
                a = snaps[ti, s].astype(np.float64)
                a = a / a.sum()
                f = estimator_f(LP, E, beta, a, spb, K)
                relerr[bi, ti, s] = abs((fex - f) / fex)
        print(f"  beta={beta:.3f}  alpha*_relerr={relerr_inf[bi]:.2e}  "
              f"T=50 med={np.median(relerr[bi,0]):.2e}  "
              f"T=max med={np.median(relerr[bi,-1]):.2e}")

    # aggregate over betas: RMS across betas, per (T, seed) -> band over seeds
    rms_over_beta = np.sqrt((relerr ** 2).mean(axis=0))          # (n_ckpt, n_seed)
    med = np.median(rms_over_beta, axis=1)
    lo  = np.percentile(rms_over_beta, 10, axis=1)
    hi  = np.percentile(rms_over_beta, 90, axis=1)
    rms_inf = np.sqrt((relerr_inf ** 2).mean())

    np.savez(os.path.join(OUT_DIR, "ablation_chainlen.npz"),
             T=CHECKPOINTS, betas=tb, relerr=relerr, relerr_inf=relerr_inf,
             rms_med=med, rms_lo=lo, rms_hi=hi, rms_inf=rms_inf)
    with open(os.path.join(OUT_DIR, "ablation_chainlen.txt"), "w") as f:
        f.write(f"# RMS-over-beta relative error vs chain length T "
                f"({N_SEEDS} seeds)\n")
        f.write(f"# T->oo (closed-form alpha*) RMS = {rms_inf:.6e}\n")
        f.write(f"{'T':>10} {'median':>14} {'p10':>14} {'p90':>14}\n")
        for t, m, l, h in zip(CHECKPOINTS, med, lo, hi):
            f.write(f"{t:>10d} {m:>14.6e} {l:>14.6e} {h:>14.6e}\n")
    print(f"\nT->oo closed-form RMS = {rms_inf:.3e}")
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()

