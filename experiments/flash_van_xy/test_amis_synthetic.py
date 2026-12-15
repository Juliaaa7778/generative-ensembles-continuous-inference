"""
Validate the MH-AMIS estimator on a synthetic problem with a known answer.

We build a fake "pool" from a family of 1-D von Mises targets,
    p_beta(x) propto exp(-beta * E(x)),  E(x) = -cos(x),
for which log Z(beta) = log(2 pi I0(beta)) is exact. Anchors are exact von
Mises densities, so the pool mimics a perfectly trained ensemble. Running the
estimator on this pool isolates estimator bugs from model-training error: any
deviation from the analytic log Z is attributable to the reweighting code.

This also checks the multi-site case by using D independent sites, where
log Z scales as D * log(2 pi I0(beta)).
"""

import math
import numpy as np
from scipy.special import logsumexp, i0e

from amis_xy import amis_estimate

RNG = np.random.default_rng(7)
D = 4                      # independent sites
ANCHORS = np.array([0.4, 0.7, 1.0, 1.4, 2.0])
SPB = 20000


def log_vm(x, kappa):
    return kappa * np.cos(x) - (np.log(i0e(kappa)) + kappa) - math.log(2 * math.pi)


def exact_logZ(beta):
    # per site: int exp(beta cos x) dx = 2 pi I0(beta)
    return D * (math.log(2 * math.pi) + math.log(i0e(beta)) + beta)


# ---- build the synthetic pool ----
K = len(ANCHORS)
N = K * SPB
energies = np.zeros(N)
logp = np.zeros((N, K))
configs = np.zeros((N, D), dtype=np.float16)

for k, b in enumerate(ANCHORS):
    # exact von Mises samples at concentration b, D independent sites
    from torch.distributions import VonMises
    import torch
    x = VonMises(torch.zeros(SPB, D, dtype=torch.float64),
                 torch.full((SPB, D), float(b), dtype=torch.float64)).sample().numpy()
    sl = slice(k * SPB, (k + 1) * SPB)
    energies[sl] = -np.cos(x).sum(axis=1)          # E = -sum_i cos(x_i)
    configs[sl] = x.astype(np.float16)
    for k2, b2 in enumerate(ANCHORS):
        logp[sl, k2] = log_vm(x, b2).sum(axis=1)

pool = dict(energies=energies, log_probs_matrix=logp, betas=ANCHORS,
            m2=np.zeros(N), configs=configs, L=np.array(1), J=np.array(1.0))

print("Synthetic check: 1-D von Mises family, D =", D, "independent sites")
print("(L is set to 1 so 'f' is reported per unit; we compare logZ directly)\n")
print(f"{'beta':>7} {'logZ AMIS':>13} {'logZ exact':>13} {'rel err':>11} {'ESS/N':>8}")

worst = 0.0
for b in [0.45, 0.6, 0.85, 1.2, 1.7, 1.95]:
    r = amis_estimate(pool, b, n_steps=K * SPB, L=1, rng=RNG, n_boot=0)
    ex = exact_logZ(b)
    rel = abs((r["logZ"] - ex) / ex)
    worst = max(worst, rel)
    print(f"{b:7.3f} {r['logZ']:13.7f} {ex:13.7f} {rel:11.2e} {r['ess_frac']:8.4f}")

print(f"\nworst relative error in logZ: {worst:.2e}")
print("PASS" if worst < 1e-3 else "FAIL -- estimator bug")
