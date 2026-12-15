"""L16 architecture comparison. The failed prototype is preserved separately."""
import torch
from torch import nn
from neural_proposal import LogHNet

class PrefixField(nn.Module):
    """Discrete s-anchor token followed by all spins, causal scalar readout.

    The last spin token sees the prefix and full configuration. No probability
    head or autoregressive sampling is used, because the output is log h.
    """
    def __init__(self, L, n_anchors, width=148, depth=2, heads=4):
        super().__init__()
        self.L, self.n_anchors = L, n_anchors
        self.anchor = nn.Embedding(n_anchors, width)
        self.spin = nn.Embedding(2, width)
        self.position = nn.Embedding(L + 1, width)
        # Construct layers independently, unlike TransformerEncoder's cloned init.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 4*width, dropout=0.,
                activation='gelu', batch_first=True, norm_first=True)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 1)
        self.register_buffer('mask', torch.triu(torch.ones(L+1,L+1,dtype=torch.bool),1), persistent=False)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
    def forward(self, n, a_idx):
        shape = n.shape[:-1]
        x = n.reshape(-1, self.L).long()
        h = torch.cat((self.anchor(a_idx.reshape(-1))[:,None],self.spin(x)),1)
        h = h + self.position.weight[None]
        for layer in self.layers:
            h = layer(h, src_mask=self.mask)
        return self.out(self.norm(h[:,-1])).reshape(shape)

def build(architecture, L=16, anchors=21):
    if architecture == 'mlp':
        return LogHNet(L, anchors, width=256, depth=4)
    if architecture == 'prefix':
        return PrefixField(L, anchors)
    raise ValueError(architecture)
