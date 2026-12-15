from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class TransformerConfig:
    beta_dim: int = 10
    phy_dim: int = 16
    max_len: int = 64
    emb_dim: int = 32
    mlp_dim: int = 128
    num_heads: int = 2
    num_layers: int = 1
    use_bias: bool = False
    device: str = "cpu"
    max_dependence: int = 8


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.emb_dim % config.num_heads == 0
        self.W_in = nn.Linear(config.emb_dim, 3 * config.emb_dim, bias=config.use_bias)
        self.W_out = nn.Linear(config.emb_dim, config.emb_dim, bias=config.use_bias)
        self.emb_dim = config.emb_dim
        self.num_heads = config.num_heads
        self.d_k = config.emb_dim // config.num_heads
        self.max_dependence = config.max_dependence

    def forward(self, x):
        """Training forward (full sequence, no cache)."""
        B, T, C = x.size()
        
        Q, K, V = self.W_in(x).split(self.emb_dim, dim=2)
        Q = Q.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        idx = torch.arange(T, device=x.device)
        causal_mask = idx[:, None] >= idx[None, :]
        dist = (idx[:, None] - idx[None, :]).abs()
        local_mask = dist < self.max_dependence
        beta_mask = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        beta_mask[:, 0] = True
        attn_mask = (causal_mask & local_mask) | beta_mask

        y = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.W_out(y)

    def forward_cached(self, x, K_cache, V_cache, pos):
        """Sampling forward (single token, with cache)."""
        B, _, C = x.size()
        
        Q, K, V = self.W_in(x).split(self.emb_dim, dim=2)
        Q = Q.view(B, 1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, 1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, 1, self.num_heads, self.d_k).transpose(1, 2)

        K_cache[:, :, pos, :] = K.squeeze(2)
        V_cache[:, :, pos, :] = V.squeeze(2)

        T = pos + 1
        k_idx = torch.arange(T, device=x.device)
        mask = ((pos - k_idx).abs() < self.max_dependence)
        mask[0] = True  # beta always visible
        
        y = F.scaled_dot_product_attention(
            Q, K_cache[:, :, :T, :], V_cache[:, :, :T, :],
            attn_mask=mask.view(1, 1, 1, T)
        )
        y = y.transpose(1, 2).contiguous().view(B, 1, C)
        return self.W_out(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.emb_dim, config.mlp_dim, bias=config.use_bias)
        self.fc2 = nn.Linear(config.mlp_dim, config.emb_dim, bias=config.use_bias)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.emb_dim, bias=config.use_bias)
        self.mha = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.emb_dim, bias=config.use_bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def forward_cached(self, x, K_cache, V_cache, pos):
        x = x + self.mha.forward_cached(self.ln1(x), K_cache, V_cache, pos)
        x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wbe=nn.Embedding(config.beta_dim, config.emb_dim),
            wte=nn.Embedding(config.phy_dim, config.emb_dim),
            wpe=nn.Embedding(config.max_len + 1, config.emb_dim),
            blocks=nn.ModuleList([Block(config) for _ in range(config.num_layers)]),
            linear=nn.Linear(config.emb_dim, config.phy_dim, bias=False),
        ))
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, x, beta_idx):
        """Training: compute log P(x | beta)."""
        B, L = x.size()
        assert L == self.config.max_len
        
        # Input: [beta, x_0, ..., x_{L-2}], Target: [x_0, ..., x_{L-1}]
        beta_emb = self.transformer.wbe(beta_idx).unsqueeze(1)
        tok_emb = self.transformer.wte(x[:, :-1])
        h = torch.cat([beta_emb, tok_emb], dim=1)
        h = h + self.transformer.wpe.weight[:L]
        
        for block in self.transformer.blocks:
            h = block(h)
        
        logits = self.transformer.linear(h)
        loss = F.cross_entropy(logits.transpose(1, 2), x, reduction="none")
        return -loss.sum(dim=1)

    @torch.no_grad()
    def sample(self, batch_size, beta_idx):
        """Sampling with KV cache."""
        device = self.config.device
        cfg = self.config
        
        # Handle beta_idx
        if isinstance(beta_idx, int):
            beta_idx = torch.full((batch_size,), beta_idx, dtype=torch.long, device=device)
        elif not isinstance(beta_idx, torch.Tensor):
            beta_idx = torch.tensor(beta_idx, dtype=torch.long, device=device)
        if beta_idx.dim() == 0:
            beta_idx = beta_idx.expand(batch_size)
        beta_idx = beta_idx.to(device)
        
        # Allocate
        d_k = cfg.emb_dim // cfg.num_heads
        K_caches = [torch.zeros(batch_size, cfg.num_heads, cfg.max_len + 1, d_k, device=device)
                    for _ in range(cfg.num_layers)]
        V_caches = [torch.zeros(batch_size, cfg.num_heads, cfg.max_len + 1, d_k, device=device)
                    for _ in range(cfg.num_layers)]
        samples = torch.zeros(batch_size, cfg.max_len, dtype=torch.long, device=device)

        # Step 0: beta → x_0
        h = self.transformer.wbe(beta_idx).unsqueeze(1) + self.transformer.wpe.weight[0:1]
        for i, block in enumerate(self.transformer.blocks):
            h = block.forward_cached(h, K_caches[i], V_caches[i], 0)
        samples[:, 0] = torch.multinomial(F.softmax(self.transformer.linear(h[:, -1]), dim=-1), 1).squeeze(1)

        # Steps 1 to L-1: x_{k-1} → x_k
        for step in range(1, cfg.max_len):
            h = self.transformer.wte(samples[:, step-1:step]) + self.transformer.wpe.weight[step:step+1]
            for i, block in enumerate(self.transformer.blocks):
                h = block.forward_cached(h, K_caches[i], V_caches[i], step)
            samples[:, step] = torch.multinomial(F.softmax(self.transformer.linear(h[:, -1]), dim=-1), 1).squeeze(1)

        return samples


BETAS = [0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28, 0.31, 0.34, 0.37, 0.4, 0.43, 0.46, 0.49, 0.52, 0.55, 0.58, 0.61, 0.64, 0.67, 0.7, 0.73, 0.76, 0.79, 0.82, 0.85, 0.88, 0.91, 0.94, 0.97, 1.0]

def beta_to_idx(beta, betas=None):
    return (betas or BETAS).index(beta)

def idx_to_beta(idx, betas=None):
    return (betas or BETAS)[idx]