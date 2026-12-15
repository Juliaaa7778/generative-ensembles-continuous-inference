"""
Bootstrap confidence envelope for the Figure-1 free-energy / logZ estimates.

Rationale (reviewer zBWC): the ~10^4 relative-error improvement claimed in Fig.1
should carry a bootstrapped confidence band, mirroring the envelope already
shown for the anchor proposals in Fig.4. No retraining is needed -- both cached
sample pools store the per-sample quantities the estimator is a deterministic
function of.

Estimator replicated (free_energy_surface.py: compute_mcmc_alpha ->
build_reweighted_pool -> logsumexp). The adaptive-MIS free energy is

    logZ_hat(beta) = log( sum_k alpha_k * mean_{i in anchor k} w_i )         (*)
    w_i            = exp( -beta * E_i - log q_mix_i )
    log q_mix_i    = logsumexp_k ( log alpha_k + log p_k(x_i) )
    f(beta)        = -logZ_hat / (beta * L^2)

where alpha_k are the mixture weights. The paper obtains alpha via a MH chain on
the pool with uniform proposals and target proportional to the uniform-mixture
weights; that chain's stationary distribution is exactly those weights, so
alpha_k is the normalized uniform-weight mass per anchor (computed here in closed
form, removing the chain's Monte-Carlo noise from the *point* estimate). Eq. (*)
is the design expectation of the paper's random reweighted sub-pool draw.

Bootstrap: for each target beta, hold alpha fixed and resample the cached pool
samples with replacement, stratified per anchor temperature (the equal-allocation
mixture design is preserved). Each replicate recomputes eq. (*), giving a
distribution of logZ_hat / f / relative-error from which we report a percentile
band. This isolates the finite-pool sampling variability of the reported
estimator.
"""
from pathlib import Path as _PortablePath  # repository-relative execution
import os
import numpy as np
from scipy.special import logsumexp

RNG_SEED = 20260724
N_BOOT   = 2000            # bootstrap replicates
CI       = 95.0            # two-sided percentile band
rng      = np.random.default_rng(RNG_SEED)

POOLS = {
    "L16_PBC": dict(
        pool=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'ising2d_original/out/L16_pbc_observables/sample_pool_pbc.npz'),
        exact_txt=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'ising2d_original/out/L16_pbc_observables/pbc_free_energy_results.txt'),
        L=16),
    "L64_OBC": dict(
        pool=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/sample_pool.npz'),
        exact_txt=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/free_energy_results.txt'),
        L=64),
}
OUT_DIR = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/bootstrap')
os.makedirs(OUT_DIR, exist_ok=True)
def process_pool(tag, cfg):
    d  = np.load(cfg["pool"], allow_pickle=True)
    E  = d["energies"].astype(np.float64)          # (N,)
    LP = d["log_probs_matrix"].astype(np.float64)  # (N, K)
    L  = cfg["L"]
    N, K = LP.shape
    spb = N // K
    print(f"\n[{tag}] N={N} K={K} samples/anchor={spb} L={L}")

    ref = np.loadtxt(cfg["exact_txt"], skiprows=2)
    tb, f_exact = ref[:, 0], ref[:, 2]

    log_qmix_uni = logsumexp(LP - np.log(K), axis=1)   # (N,) uniform mixture
    out = []
    for beta, fex in zip(tb, f_exact):
        # ---- alpha: stationary mass of the uniform-mixture MH chain per anchor
        log_wu = -beta * E - log_qmix_uni
        wu     = np.exp(log_wu - log_wu.max())
        alpha  = wu.reshape(K, spb).sum(axis=1)
        alpha /= alpha.sum()

        # ---- adaptive-MIS estimator (eq. *) at the point alpha
        log_alpha = np.log(np.clip(alpha, 1e-300, None))
        log_qmix  = logsumexp(LP + log_alpha[None, :], axis=1)     # (N,)
        log_w     = -beta * E - log_qmix                           # (N,)
        c         = log_w.max()
        w         = np.exp(log_w - c).reshape(K, spb)              # (K, spb)

        mean_k   = w.mean(axis=1)                                  # (K,)
        logZ_pt  = np.log((alpha * mean_k).sum()) + c
        f_point  = -logZ_pt / (beta * L * L)

        # ---- stratified bootstrap (alpha fixed, resample samples per anchor) ---
        boot_mean_k = np.empty((N_BOOT, K))
        for k in range(K):
            ridx = rng.integers(0, spb, size=(N_BOOT, spb))
            boot_mean_k[:, k] = w[k][ridx].mean(axis=1)
        logZ_b = np.log(boot_mean_k @ alpha) + c
        f_b    = -logZ_b / (beta * L * L)

        relerr_b = np.abs((fex - f_b) / fex)
        lo, hi   = np.percentile(relerr_b, [(100 - CI) / 2, 100 - (100 - CI) / 2])
        relerr_pt = abs((fex - f_point) / fex)

        out.append((beta, f_point, fex, relerr_pt, np.median(relerr_b),
                    lo, hi, f_b.std()))
        print(f"  beta={beta:.4f} f={f_point:.6f} relerr={relerr_pt:.3e} "
              f"CI[{lo:.2e},{hi:.2e}]")

    arr = np.array(out)
    hdr = ("beta f_point f_exact relerr_point relerr_med "
           f"relerr_lo{CI:.0f} relerr_hi{CI:.0f} f_boot_std")
    np.savetxt(os.path.join(OUT_DIR, f"bootstrap_{tag}.txt"), arr,
               header=hdr, fmt="%.10e")
    return arr


if __name__ == "__main__":
    for tag, cfg in POOLS.items():
        process_pool(tag, cfg)
    print("\nSaved bootstrap tables to", OUT_DIR)

