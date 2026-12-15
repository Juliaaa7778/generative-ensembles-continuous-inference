from dataclasses import dataclass
import numpy as np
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
        B, T, C = x.size()  # batch size, length, embedding dimension
        assert C == self.emb_dim

        Q, K, V = self.W_in(x).split(self.emb_dim, dim=2)  # (B, T, C)
        Q = Q.view(B, T, self.num_heads, self.d_k).transpose(1, 2)  # (B, num_heads, T, d_k)
        K = K.view(B, T, self.num_heads, self.d_k).transpose(1, 2)  # (B, num_heads, T, d_k)
        V = V.view(B, T, self.num_heads, self.d_k).transpose(1, 2)  # (B, num_heads, T, d_k)

        idx = torch.arange(T, device=x.device)
        causal_mask = idx[:, None] >= idx[None, :]  # (T, T)
        dist = (idx[None, :] - idx[:, None]).abs()
        local_mask = dist < self.max_dependence

        beta_mask = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        beta_mask[:, 0] = True  # beta can attend to all positions

        first_row_mask = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        first_row_mask[9:, 1:9] = True

        attn_mask = (causal_mask & local_mask) | beta_mask | first_row_mask

        y = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)  # (B, num_heads, T, d_k)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.W_out(y)

        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.emb_dim, config.mlp_dim, bias=config.use_bias)
        self.fc2 = nn.Linear(config.mlp_dim, config.emb_dim, bias=config.use_bias)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x
    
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
    
class Transformer(nn.Module):
      
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wbe=nn.Embedding(config.beta_dim, config.emb_dim),
                wte=nn.Embedding(config.phy_dim, config.emb_dim),
                wpe=nn.Embedding(config.max_len+1, config.emb_dim),
                blocks=nn.ModuleList([Block(config) for _ in range(config.num_layers)]),
                linear=nn.Linear(config.emb_dim, config.phy_dim, bias=False),
            )
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _forward(self, x, beta_idx, target=None):
        B = x.size(0)
        T_x = x.size(1)
        T = T_x + 1

        if beta_idx.dim() == 2:
            beta_idx = beta_idx.squeeze(1)

        pos = torch.arange(T, dtype=torch.long, device=self.config.device)
        
        beta_emb = self.transformer.wbe(beta_idx).unsqueeze(1)  # (B, 1, emb_dim)

        if T_x > 0:
            tok_emb = self.transformer.wte(x)  # (B, T_x, emb_dim)
            emb = torch.cat([beta_emb, tok_emb], dim=1)  # (B, T, emb_dim)
        else:   
            emb = beta_emb  # (B, 1, emb_dim)
      
        pos_emb = self.transformer.wpe(pos)
        h = emb + pos_emb
       
        # Blocks
        for block in self.transformer.blocks:
            h = block(h)

        if target is not None:
            logits = self.transformer.linear(h)
            loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        else:
            logits = self.transformer.linear(h[:, [-1], :])
            loss = None

        return logits, loss
    
    @torch.no_grad()
    def sample(self, batch_size, beta_idx):
        device = self.config.device

        # 处理 beta_idx
        if isinstance(beta_idx, int):
            beta_idx = torch.full((batch_size,), beta_idx, dtype=torch.long, device=device)
        elif not isinstance(beta_idx, torch.Tensor):
            beta_idx = torch.tensor(beta_idx, dtype=torch.long, device=device)
        if beta_idx.dim() == 0:
            beta_idx = beta_idx.expand(batch_size)
        beta_idx = beta_idx.to(device)


        x_list = []
        for step in range(self.config.max_len):
            if step == 0:
                x_current = torch.zeros((batch_size, 0), dtype=torch.long, device=device)
            else:
                x_current = torch.stack(x_list, dim=1)

            logits, _ = self._forward(x_current, beta_idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            x_next = torch.multinomial(probs, num_samples=1).squeeze(1)
            x_list.append(x_next)

        return torch.stack(x_list, dim=1)
 
    def forward(self, x, beta_idx):
        B, T = x.size()
        assert T == self.config.max_len

        x_input = x[:, :-1]  # (B, T-1)
        target = x

        _, loss = self._forward(x_input, beta_idx, target)  # (B, T-1)
        log_prob = -loss.sum(dim=1)  # (B,)
        return log_prob
    
BETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

def beta_to_idx(beta,betas=None):
    if betas is None:
        betas = BETAS
    return betas.index(beta)
def idx_to_beta(idx,betas=None):
    if betas is None:
        betas = BETAS
    return betas[idx]

if __name__ == "__main__":
    pass