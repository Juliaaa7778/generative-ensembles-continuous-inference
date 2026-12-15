import torch
import torch.nn as nn
import torch.nn.functional as F

class PrefixFieldTransformer(nn.Module):
    """Prefix-conditioned Transformer returning scalar log h(x,s_j)."""
    def __init__(self, L, n_anchors, width=128, n_layers=2, n_heads=4, max_len=None):
        super().__init__()
        self.L=L; self.n_anchors=n_anchors; self.width=width
        self.anchor=nn.Embedding(n_anchors,width)
        self.spin=nn.Linear(1,width)
        self.pos=nn.Embedding((max_len or L)+1,width)
        layer=nn.TransformerEncoderLayer(d_model=width,nhead=n_heads,
            dim_feedforward=4*width,dropout=0.,batch_first=True,
            activation='gelu',norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,n_layers)
        self.norm=nn.LayerNorm(width)
        self.out=nn.Linear(width,1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,n,a_idx):
        shape=n.shape[:-1]
        x=n.reshape(-1,self.L).float()
        ai=a_idx.reshape(-1)
        B=x.shape[0]
        tok=torch.cat([self.anchor(ai)[:,None,:], self.spin(2*x[...,None]-1)],dim=1)
        tok=tok+self.pos(torch.arange(self.L+1,device=x.device))[None,:,:]
        # prefix attends to all states, states attend causally only to prior tokens
        mask=torch.full((self.L+1,self.L+1),float('-inf'),device=x.device)
        mask[0,:]=0.
        mask[1:,0]=0.
        mask[1:,1:]=torch.triu(torch.full((self.L,self.L),float('-inf'),device=x.device),diagonal=1)
        h=self.encoder(tok,mask=mask)
        return self.out(self.norm(h[:,0])).reshape(shape)

if __name__=='__main__':
    m=PrefixFieldTransformer(16,21)
    x=torch.zeros(4,16); a=torch.arange(4)%21
    print(m(x,a).shape, sum(p.numel() for p in m.parameters()))
