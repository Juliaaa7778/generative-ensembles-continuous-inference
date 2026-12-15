"""
MH-AMIS reweighting for the 3D Ising model.

Stage 1 caches a pool: M samples per anchor, each stored with its sufficient
statistics (S2, S1) and the full vector of cross-anchor log likelihoods
ell_k' = log q(sigma | anchor k'). Stage 2 reconstructs observables at arbitrary
targets from that frozen pool.

The alpha estimator follows the paper and the 2D reference implementation exactly:
a per-sample independence-proposal MH chain on the index space {1..N} with
acceptance min(1, w~(j')/w~(j)), then the pool is *resampled* in proportion to the
per-anchor dwell counts before the alpha-weighted mixture denominator is applied.
Estimating alpha without that resampling step is biased.

Nothing in this file knows the lattice is three-dimensional. It sees a pool of
sufficient statistics and a cross-likelihood table, which is the generality claim
of the paper made concrete.
"""

import argparse
import json
import os

import numpy as np
import torch

from hamiltonian_ising3d import Ising3DHamiltonian
from model_ising3d import Ising3DFlashARModelPatch, unpatch3d
from tm_ising3d import logZ_3d


# ----------------------------------------------------------------------------
# Stage 1: cached pool
# ----------------------------------------------------------------------------

@torch.no_grad()
def build_pool(model, ham, K_np, B_np, n_per_anchor, batch, z2, L, patch_size,
               device, verbose=True):
    """
    Returns dict with S2, S1 [N], logq [N, K] and anchor index k_of [N].
    """
    n_anchor = len(K_np)
    S2_all, S1_all, k_of = [], [], []
    tok_all = []

    for k in range(n_anchor):
        got = 0
        while got < n_per_anchor:
            b = min(batch, n_per_anchor - got)
            kidx = torch.full((b,), k, dtype=torch.long, device=device)
            tok = model.sample(b, kidx)
            sp = unpatch3d(tok, L, patch_size) * 2.0 - 1.0
            S2, S1 = ham.stats(sp)
            S2_all.append(S2.cpu())
            S1_all.append(S1.cpu())
            tok_all.append(tok.cpu())
            k_of.append(torch.full((b,), k, dtype=torch.long))
            got += b
        if verbose:
            print(f"  anchor {k}: {n_per_anchor} samples", flush=True)

    S2 = torch.cat(S2_all).numpy().astype(np.float64)
    S1 = torch.cat(S1_all).numpy().astype(np.float64)
    tokens = torch.cat(tok_all)
    k_of = torch.cat(k_of).numpy()
    N = len(S2)

    # cross-anchor log likelihood table
    logq = np.empty((N, n_anchor), dtype=np.float64)
    for kp in range(n_anchor):
        out = []
        for s in range(0, N, batch):
            t = tokens[s:s + batch].to(device)
            kidx = torch.full((t.shape[0],), kp, dtype=torch.long, device=device)
            lp = model.log_prob(t, kidx)
            if z2:
                lp_f = model.log_prob((model.M - 1) - t, kidx)
                lp = torch.logsumexp(torch.stack([lp, lp_f]), 0) - np.log(2.0)
            out.append(lp.double().cpu())
        logq[:, kp] = torch.cat(out).numpy()
        if verbose:
            print(f"  cross-likelihood column {kp} done", flush=True)

    return dict(S2=S2, S1=S1, logq=logq, k_of=k_of, n_anchor=n_anchor)


# ----------------------------------------------------------------------------
# Stage 2: target-adaptive mixture
# ----------------------------------------------------------------------------

def _logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def mh_alpha(pool, K_star, B_star, n_steps, rng):
    """
    alpha_k(target) as the dwell fraction of an index-space MH chain, plus the raw
    per-anchor counts needed to resample the pool.
    """
    Kn = pool["n_anchor"]
    logq, S2, S1, k_of = pool["logq"], pool["S2"], pool["S1"], pool["k_of"]
    N = len(S2)

    log_q_uni = _logsumexp(logq - np.log(Kn), axis=1)
    log_w = K_star * S2 + B_star * S1 - log_q_uni          # uniform auxiliary weight

    cur = rng.integers(N)
    props = rng.integers(0, N, size=n_steps)
    lr = np.log(rng.random(n_steps))
    counts = np.zeros(Kn, dtype=np.int64)
    for i in range(n_steps):
        p = props[i]
        d = log_w[p] - log_w[cur]
        if d >= 0 or lr[i] < d:
            cur = p
        counts[k_of[cur]] += 1
    return counts / n_steps, counts


def amis_estimate(pool, K_star, B_star, n_mcmc, rng, adaptive=True):
    """
    Free energy and observables at (K_star, B_star).

    adaptive=True is MH-AMIS: alpha from the chain, pool resampled by the dwell
    counts. adaptive=False is the uniform-mixture (balance heuristic) baseline.
    """
    Kn = pool["n_anchor"]
    S2, S1, logq, k_of = pool["S2"], pool["S1"], pool["logq"], pool["k_of"]
    N = len(S2)
    per = N // Kn

    if adaptive:
        alpha, counts = mh_alpha(pool, K_star, B_star, n_mcmc, rng)
        # resample the pool in proportion to the dwell counts (Sec. 4.2)
        sel = []
        for k in range(Kn):
            nd = counts[k]
            if nd == 0:
                continue
            base = np.nonzero(k_of == k)[0]
            sel.append(rng.choice(base, size=nd, replace=nd > len(base)))
        sel = np.concatenate(sel)
        S2, S1, logq = S2[sel], S1[sel], logq[sel]
    else:
        alpha = np.ones(Kn) / Kn

    log_alpha = np.log(np.clip(alpha, 1e-300, None))
    log_q_mix = _logsumexp(logq + log_alpha[None, :], axis=1)
    log_w = K_star * S2 + B_star * S1 - log_q_mix

    n = len(log_w)
    logZ = _logsumexp(log_w) - np.log(n)

    wn = np.exp(log_w - np.max(log_w))
    wn = wn / wn.sum()
    ess = 1.0 / np.sum(wn ** 2) / n

    S2_m = float(np.sum(wn * S2))
    S2_2 = float(np.sum(wn * S2 ** 2))
    # At B=0 the signed magnetization is identically zero by Z2 symmetry, so the
    # spontaneous magnetization must be reported as <|m|>. The signed estimator is
    # kept for the B != 0 runs, where Z2 is explicitly broken and the sign is physical.
    return dict(logZ=float(logZ), ess=float(ess), alpha=alpha,
                S2=S2_m, m_per_site=float(np.sum(wn * S1)),
                abs_m_per_site=float(np.sum(wn * np.abs(S1))),
                Cv_num=(S2_2 - S2_m ** 2))


def bootstrap(pool, K_star, B_star, n_mcmc, rng, adaptive, n_boot):
    """
    Stratified bootstrap over the cached pool.

    Resampling is done *within each anchor block*, keeping n_per_anchor fixed: the
    pool is a stratified design, so resampling iid across the whole pool would
    perturb the per-anchor allocation and measure the variance of a different
    estimator. Each replicate re-runs the MH chain, so the reported interval
    includes the variance of the alpha estimate itself, not just of the samples.

    Returns dict of key -> (lo, hi) at the 2.5/97.5 percentiles.
    """
    Kn = pool["n_anchor"]
    k_of = pool["k_of"]
    blocks = [np.nonzero(k_of == k)[0] for k in range(Kn)]
    keys = ("logZ", "ess", "S2", "m_per_site", "abs_m_per_site", "Cv_num")
    acc = {k: [] for k in keys}

    for _ in range(n_boot):
        sel = np.concatenate([rng.choice(bk, size=len(bk), replace=True)
                              for bk in blocks])
        sub = dict(S2=pool["S2"][sel], S1=pool["S1"][sel],
                   logq=pool["logq"][sel], k_of=k_of[sel], n_anchor=Kn)
        r = amis_estimate(sub, K_star, B_star, n_mcmc, rng, adaptive=adaptive)
        for k in keys:
            acc[k].append(r[k])

    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--n_per_anchor", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--n_mcmc", type=int, default=92000)
    ap.add_argument("--n_targets", type=int, default=41)
    ap.add_argument("--beta_min", type=float, default=0.10)
    ap.add_argument("--beta_max", type=float, default=0.50)
    ap.add_argument("--n_boot", type=int, default=200,
                    help="stratified bootstrap replicates per target (0 disables)")
    ap.add_argument("--n_mcmc_boot", type=int, default=20000,
                    help="shorter MH chain inside each bootstrap replicate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()

    device = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    ta = argparse.Namespace(**ck["args"])
    K_np, B_np = ck["K"], ck["B"]
    rng = np.random.default_rng(a.seed)

    ham = Ising3DHamiltonian(ta.L, device, ta.boundary)
    N = ham.n
    model = Ising3DFlashARModelPatch(
        L=ta.L, beta_bins=len(K_np), M=2, patch_size=ta.patch_size,
        token_dim=ta.token_dim, pos_dim=ta.pos_dim, n_layers=ta.n_layers,
        n_heads=ta.n_heads, device=a.device).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    print(f"building pool: {len(K_np)} anchors x {a.n_per_anchor}", flush=True)
    pool = build_pool(model, ham, K_np, B_np, a.n_per_anchor, a.batch,
                      ta.z2, ta.L, ta.patch_size, device)

    targets = np.linspace(a.beta_min, a.beta_max, a.n_targets)
    rows = []
    print(f"\n{'beta':>8} {'f_amis':>12} {'f_exact':>12} {'rel.err':>10} "
          f"{'ess_mh':>8} {'ess_uni':>8} {'relerr_uni':>11}", flush=True)
    for b in targets:
        ex = logZ_3d(float(b), 0.0, ta.L, ta.boundary, device=a.device)
        f_ex = -ex / (b * N)
        r_mh = amis_estimate(pool, float(b), 0.0, a.n_mcmc, rng, adaptive=True)
        r_un = amis_estimate(pool, float(b), 0.0, a.n_mcmc, rng, adaptive=False)
        f_mh = -r_mh["logZ"] / (b * N)
        f_un = -r_un["logZ"] / (b * N)
        e_mh = abs(f_mh - f_ex) / abs(f_ex)
        e_un = abs(f_un - f_ex) / abs(f_ex)
        rows.append(dict(beta=float(b), f_exact=f_ex, f_mh=f_mh, f_uni=f_un,
                         relerr_mh=e_mh, relerr_uni=e_un,
                         ess_mh=r_mh["ess"], ess_uni=r_un["ess"],
                         m_mh=r_mh["m_per_site"] / N,
                         absm_mh=r_mh["abs_m_per_site"] / N,
                         Cv_mh=b ** 2 * r_mh["Cv_num"] / N))
        if a.n_boot > 0:
            ci_mh = bootstrap(pool, float(b), 0.0, a.n_mcmc_boot, rng, True, a.n_boot)
            ci_un = bootstrap(pool, float(b), 0.0, a.n_mcmc_boot, rng, False, a.n_boot)
            # f = -logZ/(beta N) is decreasing in logZ, so the interval flips
            rows[-1].update(
                f_mh_lo=-ci_mh["logZ"][1] / (b * N),
                f_mh_hi=-ci_mh["logZ"][0] / (b * N),
                f_uni_lo=-ci_un["logZ"][1] / (b * N),
                f_uni_hi=-ci_un["logZ"][0] / (b * N),
                ess_mh_lo=ci_mh["ess"][0], ess_mh_hi=ci_mh["ess"][1],
                ess_uni_lo=ci_un["ess"][0], ess_uni_hi=ci_un["ess"][1],
                Cv_mh_lo=b ** 2 * ci_mh["Cv_num"][0] / N,
                Cv_mh_hi=b ** 2 * ci_mh["Cv_num"][1] / N,
                absm_mh_lo=ci_mh["abs_m_per_site"][0] / N,
                absm_mh_hi=ci_mh["abs_m_per_site"][1] / N)
        print(f"{b:8.4f} {f_mh:12.6f} {f_ex:12.6f} {e_mh:10.2e} "
              f"{r_mh['ess']:8.3f} {r_un['ess']:8.3f} {e_un:11.2e}", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(dict(L=ta.L, boundary=ta.boundary, N=N,
                       anchors=K_np.tolist(),
                       n_per_anchor=a.n_per_anchor, n_mcmc=a.n_mcmc,
                       n_boot=a.n_boot, n_mcmc_boot=a.n_mcmc_boot,
                       ci_level=0.95, seed=a.seed, rows=rows), fh, indent=2)
    em = np.array([r["relerr_mh"] for r in rows])
    eu = np.array([r["relerr_uni"] for r in rows])
    print(f"\nMH-AMIS  median rel.err {np.median(em):.3e}  max {em.max():.3e}")
    print(f"Uniform  median rel.err {np.median(eu):.3e}  max {eu.max():.3e}")
    print(f"ESS/N    MH {np.mean([r['ess_mh'] for r in rows]):.3f}  "
          f"uni {np.mean([r['ess_uni'] for r in rows]):.3f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
