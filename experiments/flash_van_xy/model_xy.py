"""
Multi-temperature autoregressive model for the 2D XY model.

Mirrors the structure of the Ising model used in the main experiments
(model_ising.IsingFlashARModelPatchMultiTemp): a shared Transformer with a
prepended beta token jointly parameterises all K anchor distributions
q_theta(x | beta_k), and exact ancestral sampling with tractable normalised
likelihoods is available.

The only structural change is the output head. Ising sites are categorical, so
its head emits logits over a discrete patch vocabulary. XY sites are angles on
the circle, so each site is modelled by a mixture of von Mises components,

    q(x_i | x_{<i}, beta) = sum_m w_m VM(x_i; mu_m, kappa_m),

which is a properly normalised density on [-pi, pi) -- verified by numerical
integration in test_xy.py. Angles enter the sequence as (cos, sin) pairs so the
input encoding is continuous and periodic.

Patching is not used: unlike binary spins, an angle cannot be bit-packed into a
finite vocabulary, so the sequence length is the number of free sites,
n_free = L*L - 1 (the first angle is pinned to break U(1)).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import TransformerStack
from von_mises import sample_von_mises, log_von_mises

try:
    from flash_attn import flash_attn_with_kvcache
    FLASH_ATTN_KV_AVAILABLE = True
except ImportError:
    FLASH_ATTN_KV_AVAILABLE = False

# Lower bound on kappa keeps log I0 and the rejection sampler well conditioned.
KAPPA_MIN = 1e-3


class XYARMultiTemp(nn.Module):
    """
    Sequence seen by the Transformer (length n_free):
        input:  [beta,  x_0,   x_1,  ..., x_{n_free-2}]
        target: [x_0,   x_1,   x_2,  ..., x_{n_free-1}]
    """

    def __init__(
        self,
        L: int,
        beta_bins: int,
        n_mixture: int = 8,
        token_dim: int = 64,
        pos_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        device: str = "cuda:0",
        flash_dtype: str = "float16",
    ):
        super().__init__()
        self.L = L
        self.n = L * L
        self.n_free = self.n - 1
        self.n_mixture = n_mixture
        self.token_dim = token_dim
        self.pos_dim = pos_dim
        self.d_model = token_dim + pos_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.device = device
        self.dtype = getattr(torch, flash_dtype)

        self.fc_in = nn.Linear(2, token_dim)                  # (cos, sin) -> token
        self.wbe = nn.Embedding(beta_bins, token_dim)         # beta token
        self.pos_emb = nn.Embedding(self.n_free + 1, pos_dim)  # +1 for beta slot

        self.transformer = TransformerStack(
            n_layers, self.d_model, n_heads, self.d_model * 4, self.n_free + 1, dropout=0.0
        )
        self.head = nn.Linear(self.d_model, 3 * n_mixture)     # logits, mu, kappa

        self.apply(self._init_weights)
        self.to(device)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ---- mixture parameters from hidden state ----
    def _mixture_params(self, h):
        log_w, mu, raw_kappa = self.head(h).chunk(3, dim=-1)
        return (F.log_softmax(log_w, dim=-1),
                mu,
                F.softplus(raw_kappa) + KAPPA_MIN)

    def _angle_token(self, angles):
        return self.fc_in(torch.stack([angles.cos(), angles.sin()], dim=-1))

    def _build_sequence(self, angles, beta_idx):
        """Input sequence: beta token followed by all but the last angle."""
        B = angles.shape[0]
        if beta_idx.dim() == 2:
            beta_idx = beta_idx.squeeze(1)
        tok = self._angle_token(angles)                       # [B, n_free, token_dim]
        seq = torch.cat([self.wbe(beta_idx).unsqueeze(1), tok[:, :-1]], dim=1)
        pos = self.pos_emb(torch.arange(seq.shape[1], device=angles.device))
        return torch.cat([seq, pos.unsqueeze(0).expand(B, -1, -1)], dim=-1)

    def log_prob(self, angles: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        """
        log q(x | beta) for the n_free free angles.

        Args:
            angles:   [B, n_free] in [-pi, pi)
            beta_idx: [B] anchor indices
        Returns:
            [B] log densities.
        """
        h = self.transformer(self._build_sequence(angles, beta_idx))
        log_w, mu, kappa = self._mixture_params(h)
        comp = log_w + log_von_mises(angles.unsqueeze(-1), mu, kappa)
        return torch.logsumexp(comp, dim=-1).sum(dim=-1)

    # ---- KV-cached ancestral sampling ----
    def _step_with_cache(self, h, k_caches, v_caches, cache_seqlens):
        B = h.shape[0]
        H = self.n_heads
        D = self.d_model // H
        for lyr, layer in enumerate(self.transformer.layers):
            qkv = F.linear(layer.norm1(h), layer.attn.in_proj_weight, layer.attn.in_proj_bias)
            q, k_new, v_new = qkv.chunk(3, dim=-1)
            out = flash_attn_with_kvcache(
                q=q.view(B, 1, H, D).to(self.dtype),
                k_cache=k_caches[lyr],
                v_cache=v_caches[lyr],
                k=k_new.view(B, 1, H, D).to(self.dtype),
                v=v_new.view(B, 1, H, D).to(self.dtype),
                cache_seqlens=cache_seqlens,
                causal=True,
            ).float()
            h = h + out.view(B, 1, self.d_model)
            h = layer.norm2(h)
            h = h + layer.ff(h)
        return h

    @torch.no_grad()
    def sample(self, batch_size: int, beta_idx: torch.Tensor) -> torch.Tensor:
        """Exact ancestral sampling. Returns [B, n_free] angles in [-pi, pi)."""
        if not FLASH_ATTN_KV_AVAILABLE:
            return self._sample_naive(batch_size, beta_idx)

        device = torch.device(self.device)
        B, H = batch_size, self.n_heads
        D = self.d_model // H

        if isinstance(beta_idx, int):
            beta_idx = torch.full((B,), beta_idx, dtype=torch.long, device=device)
        beta_idx = beta_idx.to(device)
        if beta_idx.dim() == 0:
            beta_idx = beta_idx.expand(B)

        k_caches = [torch.zeros(B, self.n_free + 1, H, D, device=device, dtype=self.dtype)
                    for _ in range(self.n_layers)]
        v_caches = [torch.zeros_like(k) for k in k_caches]
        cache_seqlens = torch.zeros(B, dtype=torch.int32, device=device)

        angles = torch.zeros(B, self.n_free, device=device)
        token = self.wbe(beta_idx).unsqueeze(1)

        for i in range(self.n_free):
            pos = self.pos_emb(torch.tensor([i], device=device)).unsqueeze(0).expand(B, -1, -1)
            h = self._step_with_cache(torch.cat([token, pos], dim=-1),
                                      k_caches, v_caches, cache_seqlens)
            cache_seqlens += 1

            log_w, mu, kappa = self._mixture_params(h.squeeze(1))
            comp = torch.multinomial(log_w.exp(), 1)
            a = sample_von_mises(mu.gather(1, comp).squeeze(1),
                                 kappa.gather(1, comp).squeeze(1))
            angles[:, i] = a
            token = self._angle_token(a).unsqueeze(1)

        return angles

    @torch.no_grad()
    def _sample_naive(self, batch_size, beta_idx):
        """Fallback without flash-attn KV cache (used only in tests)."""
        device = torch.device(self.device)
        B = batch_size
        if isinstance(beta_idx, int):
            beta_idx = torch.full((B,), beta_idx, dtype=torch.long, device=device)
        beta_idx = beta_idx.to(device)
        angles = torch.zeros(B, self.n_free, device=device)
        for i in range(self.n_free):
            h = self.transformer(self._build_sequence(angles, beta_idx))[:, i]
            log_w, mu, kappa = self._mixture_params(h)
            comp = torch.multinomial(log_w.exp(), 1)
            angles[:, i] = sample_von_mises(mu.gather(1, comp).squeeze(1),
                                            kappa.gather(1, comp).squeeze(1))
        return angles


class ReflectionSymmetrized(nn.Module):
    """
    Enforces the residual Z2 reflection symmetry x -> -x of the XY model.

    After pinning x_0 = 0 to break the global U(1) rotation, the energy retains
    the exact symmetry E(x) = E(-x). Symmetrising the density,

        q_sym(x) = [q(x) + q(-x)] / 2,

    guarantees both reflection-related modes carry equal weight and prevents the
    ansatz from collapsing onto one of them in the ordered phase. This plays the
    same role as the Z2 spin-flip symmetrisation used for the Ising experiments.
    """

    def __init__(self, base_model: XYARMultiTemp):
        super().__init__()
        self.model = base_model

    def log_prob(self, angles, beta_idx):
        lp = self.model.log_prob(angles, beta_idx)
        lp_ref = self.model.log_prob(-angles, beta_idx)
        return torch.logaddexp(lp, lp_ref) - math.log(2.0)

    def forward(self, angles, beta_idx):
        return self.log_prob(angles, beta_idx)

    @torch.no_grad()
    def sample(self, batch_size, beta_idx):
        angles = self.model.sample(batch_size, beta_idx)
        flip = torch.randint(2, (batch_size, 1), device=angles.device,
                             dtype=angles.dtype) * 2 - 1
        return angles * flip

    @property
    def n_free(self):
        return self.model.n_free

    def state_dict(self, **kwargs):
        return self.model.state_dict(**kwargs)

    def load_state_dict(self, sd, **kwargs):
        return self.model.load_state_dict(sd, **kwargs)
