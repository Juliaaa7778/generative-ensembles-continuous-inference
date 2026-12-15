"""
Exact von Mises sampling on GPU (Best-of-Fisher rejection algorithm).

The standard torch.distributions.VonMises sampler performs a host
synchronisation on every call, which dominates the cost of the autoregressive
inner loop (255 sequential calls per configuration): measured 3.3 s versus
0.8 s per sweep.

This implementation runs `n_fixed` rejection rounds unconditionally (no sync),
then falls back to a sync-checked loop for any element still unaccepted. The
per-round acceptance probability of Best-of-Fisher is bounded below by ~0.658
for all kappa, so after 12 rounds the expected number of unaccepted elements in
a batch of 10^4 is below 10^-2 and the fallback loop essentially never runs.
Crucially, the result is *exactly* von Mises distributed -- the fixed rounds are
an optimisation, not an approximation. This matters because the importance
weights require samples drawn from precisely the density whose log-probability
we evaluate.
"""

import math
import torch

# Per-round acceptance is >= 0.658 for all kappa; 12 rounds leaves a
# ~2.5e-6 per-element failure probability, handled exactly by the fallback.
N_FIXED_ROUNDS = 12
MAX_EXTRA_ROUNDS = 500


def _fisher_round(mu, kappa, r, x, done):
    """One Best-of-Fisher proposal round. Returns updated (x, done)."""
    u1, u2, u3 = torch.rand(3, *mu.shape, device=mu.device, dtype=mu.dtype)
    z = torch.cos(math.pi * u1)
    f = (1.0 + r * z) / (r + z)
    c = kappa * (r - f)
    accept = (c * (2.0 - c) - u2 > 0) | ((c / u2.clamp_min(1e-300)).log() + 1.0 - c >= 0)
    proposal = torch.sign(u3 - 0.5) * f.clamp(-1.0, 1.0).acos()
    x = torch.where(accept & ~done, proposal, x)
    return x, done | accept


def sample_von_mises(mu: torch.Tensor, kappa: torch.Tensor,
                     n_fixed: int = N_FIXED_ROUNDS) -> torch.Tensor:
    """
    Draw exact von Mises samples, elementwise, with mean `mu` and
    concentration `kappa` (same shape). Returns angles wrapped to [-pi, pi).
    """
    kappa = kappa.clamp_min(1e-4)
    tau = 1.0 + (1.0 + 4.0 * kappa ** 2).sqrt()
    rho = (tau - (2.0 * tau).sqrt()) / (2.0 * kappa)
    r = (1.0 + rho ** 2) / (2.0 * rho)

    x = torch.zeros_like(mu)
    done = torch.zeros_like(mu, dtype=torch.bool)

    for _ in range(n_fixed):
        x, done = _fisher_round(mu, kappa, r, x, done)

    extra = 0
    while not bool(done.all()):
        x, done = _fisher_round(mu, kappa, r, x, done)
        extra += 1
        if extra > MAX_EXTRA_ROUNDS:
            raise RuntimeError("von Mises rejection sampler failed to converge")

    return ((x + mu + math.pi) % (2.0 * math.pi)) - math.pi


def log_von_mises(x: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """log density of VonMises(mu, kappa) at x, elementwise."""
    # log I0(k) = log i0e(k) + k, stable for large kappa.
    log_i0 = torch.special.i0e(kappa).log() + kappa
    return kappa * torch.cos(x - mu) - log_i0 - math.log(2.0 * math.pi)
