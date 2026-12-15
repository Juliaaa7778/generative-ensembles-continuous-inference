"""
Patch-based autoregressive model for the 3D Ising model.

The point of this file is how little it has to change relative to model_ising.py.
The Transformer in attention.py is a plain 1D causal stack with learned positional
embeddings and no 2D inductive bias at all, so the same ansatz absorbs 3D once the
tokenisation is redefined:

    2D:  patch = p x p spins    -> vocab 2^(p^2),  n_tokens = (L/p)^2
    3D:  patch = p x p x p      -> vocab 2^(p^3),  n_tokens = (L/p)^3

At p = 2 that means a 256-symbol vocabulary and (L/2)^3 tokens. The anchor token is
still prepended at position 0, and log_prob / sample are untouched apart from the
sequence length. Sites are ordered (z, y, x) with z slowest, matching
Ising3DHamiltonian.stats and the layer ordering of tm_ising3d.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_ar import FlashARModelBase

try:
    from flash_attn import flash_attn_with_kvcache
    FLASH_ATTN_KV_AVAILABLE = True
except ImportError:
    FLASH_ATTN_KV_AVAILABLE = False


def unpatch3d(tokens: torch.Tensor, L: int, patch_size: int = 2) -> torch.Tensor:
    """
    Decode patch tokens into a flat spin grid.

    Args:
        tokens: [B, n_patches] integers in [0, 2^(p^3)).
        L: linear lattice size, divisible by patch_size.
        patch_size: p.
    Returns:
        [B, L^3] float in {0, 1}, ordered (z, y, x) with z slowest.
    """
    B, n = tokens.shape
    p = patch_size
    assert L % p == 0, (
        f"patch_size={p} does not divide L={L}; integer division would silently "
        f"drop {L % p} site(s) per axis. Use p=1 for odd L (e.g. L=5)."
    )
    pd = ph = pw = L // p
    bits = p ** 3
    assert n == pd * ph * pw, f"expected {pd*ph*pw} tokens, got {n}"

    shifts = torch.arange(bits - 1, -1, -1, device=tokens.device)
    b = (tokens.unsqueeze(-1) >> shifts) & 1                  # [B, n, p^3]

    # [B, pd, ph, pw, p, p, p] -> interleave block and inner index per axis
    b = b.view(B, pd, ph, pw, p, p, p)
    grid = b.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(B, L, L, L)
    return grid.view(B, L ** 3).float()


def patchify3d(spins01: torch.Tensor, L: int, patch_size: int = 2) -> torch.Tensor:
    """Inverse of unpatch3d. Takes [B, L^3] in {0, 1}, returns [B, n_patches] longs."""
    B = spins01.shape[0]
    p = patch_size
    assert L % p == 0, f"patch_size={p} does not divide L={L}; use p=1 for odd L."
    pd = ph = pw = L // p
    bits = p ** 3
    g = spins01.view(B, L, L, L).long()
    b = g.view(B, pd, p, ph, p, pw, p).permute(0, 1, 3, 5, 2, 4, 6).contiguous()
    b = b.view(B, pd * ph * pw, bits)
    shifts = torch.arange(bits - 1, -1, -1, device=spins01.device)
    return (b << shifts).sum(dim=-1)


class Ising3DFlashARModelPatch(FlashARModelBase):
    """
    Anchor-conditioned patch model for an L x L x L Ising lattice.

    Sequence seen by the Transformer (length P = (L/p)^3):
        input:  [anchor,  patch_0, ..., patch_{P-2}]
        target: [patch_0, patch_1, ..., patch_{P-1}]

    `beta_bins` is the number of anchors; the conditioning token indexes an anchor,
    which in the field case is a point (K_k, B_k) and in the zero-field case is
    just beta_k. The model never sees K or B numerically, exactly as in 2D.
    """

    def __init__(
        self,
        L: int,
        beta_bins: int = 10,
        M: int = 2,
        patch_size: int = 2,
        token_dim: int = 64,
        pos_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        device: str = "cuda:0",
        flash_dtype: str = "float16",
        **kwargs,
    ):
        self.L = L
        self.patch_size = patch_size
        self.base_M = M
        self.token_dim = token_dim

        if L % patch_size != 0:
            raise ValueError(
                f"patch_size={patch_size} must divide L={L}. For odd L (e.g. L=5) "
                f"use patch_size=1: {L**3} tokens of vocab {M}."
            )
        n_patches = (L // patch_size) ** 3
        M_patched = M ** (patch_size ** 3)

        super().__init__(
            n_sites=n_patches,
            M=M_patched,
            token_dim=token_dim,
            pos_dim=pos_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            device=device,
            flash_dtype=flash_dtype,
        )

        self.wbe = nn.Embedding(beta_bins, token_dim).to(device)
        self.pos_emb = nn.Embedding(n_patches + 1, pos_dim).to(device)

    def _forward(self, x: torch.Tensor, beta_idx: torch.Tensor, target=None):
        B = x.size(0)
        T_x = x.size(1)
        T = T_x + 1

        if beta_idx.dim() == 2:
            beta_idx = beta_idx.squeeze(1)

        pos = torch.arange(T, dtype=torch.long, device=self.device)
        pos_emb_all = self.pos_emb(pos)

        beta_tok = self.wbe(beta_idx)
        beta_pos = pos_emb_all[0].unsqueeze(0).expand(B, -1)
        beta_h = torch.cat([beta_tok, beta_pos], dim=-1).unsqueeze(1)

        if T_x > 0:
            site_tok = self.fc_in(x)
            site_pos = pos_emb_all[1:T].unsqueeze(0).expand(B, -1, -1)
            site_h = torch.cat([site_tok, site_pos], dim=-1)
            h = torch.cat([beta_h, site_h], dim=1)
        else:
            h = beta_h

        for layer in self.transformer.layers:
            h = layer(h)

        logits = self.fc_out(h)
        loss = None
        if target is not None:
            loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        return logits, loss

    def log_prob(self, tokens: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        """log q(tokens | anchor). tokens are patch tokens [B, n_patches]."""
        _, loss = self._forward(tokens[:, :-1], beta_idx, tokens)
        return -loss.sum(dim=1)

    @torch.no_grad()
    def sample(self, batch_size: int, beta_idx: torch.Tensor) -> torch.Tensor:
        """Ancestral sampling with KV-cache. Returns patch tokens [B, n_patches]."""
        device = self.device
        B = batch_size
        N = self.n
        H = self.n_heads
        D = self.d_model // H

        if isinstance(beta_idx, int):
            beta_idx = torch.full((B,), beta_idx, dtype=torch.long, device=device)
        elif not isinstance(beta_idx, torch.Tensor):
            beta_idx = torch.tensor(beta_idx, dtype=torch.long, device=device)
        if beta_idx.dim() == 0:
            beta_idx = beta_idx.expand(B)
        beta_idx = beta_idx.to(device)

        samples = torch.zeros((B, N), dtype=torch.long, device=device)
        k_caches = [torch.zeros(B, N + 1, H, D, device=device, dtype=self.dtype)
                    for _ in range(self.n_layers)]
        v_caches = [torch.zeros_like(k) for k in k_caches]
        cache_seqlens = torch.zeros(B, dtype=torch.int32, device=device)

        beta_tok = self.wbe(beta_idx)
        beta_pos = self.pos_emb(torch.tensor([0], device=device))
        h = torch.cat([beta_tok, beta_pos.expand(B, -1)], dim=-1).unsqueeze(1)
        h = self._process_layers_with_cache(h, k_caches, v_caches, cache_seqlens)
        cache_seqlens += 1
        logits = self.fc_out(h).squeeze(1)
        samples[:, 0] = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(1)

        for i in range(1, N):
            site_tok = self.fc_in(samples[:, i - 1].unsqueeze(1))
            site_pos = self.pos_emb(torch.tensor([i], device=device))
            h = torch.cat([site_tok, site_pos.unsqueeze(0).expand(B, 1, -1)], dim=-1)
            h = self._process_layers_with_cache(h, k_caches, v_caches, cache_seqlens)
            cache_seqlens += 1
            logits = self.fc_out(h).squeeze(1)
            samples[:, i] = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(1)

        return samples

    def _process_layers_with_cache(self, h, k_caches, v_caches, cache_seqlens):
        B = h.shape[0]
        H = self.n_heads
        D = self.d_model // H

        for lyr, layer in enumerate(self.transformer.layers):
            qkv = F.linear(layer.norm1(h), layer.attn.in_proj_weight,
                           layer.attn.in_proj_bias)
            q, k_new, v_new = qkv.chunk(3, dim=-1)
            q = q.view(B, 1, H, D).to(self.dtype)
            k_new = k_new.view(B, 1, H, D).to(self.dtype)
            v_new = v_new.view(B, 1, H, D).to(self.dtype)

            out = flash_attn_with_kvcache(
                q=q, k_cache=k_caches[lyr], v_cache=v_caches[lyr],
                k=k_new, v=v_new, cache_seqlens=cache_seqlens, causal=True,
            ).float()

            h = h + out.view(B, 1, self.d_model)
            h = layer.norm2(h)
            h = h + layer.ff(h)
        return h
