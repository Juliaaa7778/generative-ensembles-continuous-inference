"""N-spin adaptation of flash_van's beta-token, pre-norm autoregressive Transformer.

No lattice patches, forced half precision, or dropout. The cached sampler and
teacher-forced likelihood share all weights and the same attention operation.
Configurations at the public boundary are always 0/1, shape [batch, N].
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    n: int = 20
    beta_bins: int = 4
    token_dim: int = 16
    pos_dim: int = 48
    layers: int = 2
    heads: int = 4
    z2: bool = True

    def to_dict(self):
        return asdict(self)


class Attention(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        if d % heads: raise ValueError('hidden width must be divisible by heads')
        self.heads=heads
        self.qkv=nn.Linear(d,3*d)

    def forward(self,x,cache=None,incremental=False):
        b,t,d=x.shape
        q,k,v=[y.reshape(b,t,self.heads,d//self.heads).transpose(1,2)
               for y in self.qkv(x).chunk(3,-1)]
        if incremental:
            if cache is not None:
                k=torch.cat([cache[0],k],dim=2)
                v=torch.cat([cache[1],v],dim=2)
            new_cache=(k,v)
        else:
            new_cache=None
        # Incremental query is the last position and can attend all cached keys.
        out=F.scaled_dot_product_attention(q,k,v,is_causal=not incremental,dropout_p=0.)
        return out.transpose(1,2).reshape(b,t,d),new_cache


class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.norm1=nn.LayerNorm(d)
        self.attn=Attention(d,heads)
        self.norm2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.ReLU(),nn.Linear(4*d,d))

    def forward(self,x,cache=None,incremental=False):
        a,new_cache=self.attn(self.norm1(x),cache,incremental)
        x=x+a
        x=x+self.ff(self.norm2(x))
        return x,new_cache


class WPEModel(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.config=config
        self.spin=nn.Embedding(2,config.token_dim)
        self.beta=nn.Embedding(config.beta_bins,config.token_dim)
        self.position=nn.Embedding(config.n,config.pos_dim)
        d=config.token_dim+config.pos_dim
        self.blocks=nn.ModuleList([Block(d,config.heads) for _ in range(config.layers)])
        self.output=nn.Linear(d,2)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module,(nn.Linear,nn.Embedding)):
            nn.init.normal_(module.weight,std=.02)
        if isinstance(module,nn.Linear): nn.init.zeros_(module.bias)

    @property
    def device(self):
        return self.spin.weight.device

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def conditional_logits(self,bits,beta_indices):
        b,t=bits.shape
        if t<1 or t>self.config.n: raise ValueError('invalid sequence length')
        beta_indices=beta_indices.to(device=self.device,dtype=torch.long)
        tokens=torch.cat([self.beta(beta_indices)[:,None,:],self.spin(bits[:,:-1].long())],dim=1)
        pos=self.position(torch.arange(t,device=self.device))[None].expand(b,-1,-1)
        h=torch.cat([tokens,pos],dim=-1)
        for block in self.blocks: h,_=block(h)
        return self.output(h)

    def base_log_prob(self,bits,beta_indices):
        lp=F.log_softmax(self.conditional_logits(bits,beta_indices),dim=-1)
        return lp.gather(-1,bits.long().unsqueeze(-1)).squeeze(-1).sum(-1)

    def log_prob(self,bits,beta_indices):
        if bits.shape[1]!=self.config.n: raise ValueError('log_prob expects full N spins')
        if not self.config.z2: return self.base_log_prob(bits,beta_indices)
        lp=self.base_log_prob(torch.cat([bits,1-bits]),torch.cat([beta_indices,beta_indices]))
        a,b=lp.chunk(2)
        return torch.logaddexp(a,b)-math.log(2.)

    def forward(self,bits,beta_indices):
        return self.log_prob(bits,beta_indices)

    @torch.no_grad()
    def sample(self,beta_indices,generator=None,cached=True,return_base_logprob=False):
        beta_indices=beta_indices.to(device=self.device,dtype=torch.long)
        b=len(beta_indices)
        bits=torch.zeros((b,self.config.n),dtype=torch.long,device=self.device)
        caches=[None]*len(self.blocks)
        sampled_lp=torch.zeros(b,device=self.device,dtype=self.spin.weight.dtype)
        for i in range(self.config.n):
            if cached:
                tok=self.beta(beta_indices) if i==0 else self.spin(bits[:,i-1])
                pos=self.position.weight[i].expand(b,-1)
                h=torch.cat([tok,pos],dim=-1)[:,None,:]
                for k,block in enumerate(self.blocks):
                    h,caches[k]=block(h,caches[k],incremental=True)
                logits=self.output(h[:,0])
            else:
                logits=self.conditional_logits(bits[:,:i+1],beta_indices)[:,-1]
            lp=F.log_softmax(logits,dim=-1)
            x=torch.multinomial(lp.exp(),1,generator=generator).squeeze(-1)
            bits[:,i]=x
            sampled_lp+=lp.gather(1,x[:,None]).squeeze(-1)
        if return_base_logprob:
            # Test hook returns the unsymmetrized sample and its actual draw probability.
            return bits,sampled_lp
        if self.config.z2:
            flips=torch.randint(2,(b,1),device=self.device,generator=generator)
            bits=torch.where(flips.bool(),1-bits,bits)
        return bits


def checkpoint_payload(model,betas,instance_hash,**metadata):
    return {'schema_version':1,'config':model.config.to_dict(),'betas':list(betas),
            'instance_hash':instance_hash,'state_dict':model.state_dict(),**metadata}


def load_model(path,device='cpu',expected_instance=None):
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    if ckpt.get('schema_version')!=1: raise ValueError('unsupported checkpoint schema')
    if expected_instance and ckpt['instance_hash']!=expected_instance:
        raise ValueError('checkpoint and instance hashes differ')
    model=WPEModel(ModelConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model,ckpt
