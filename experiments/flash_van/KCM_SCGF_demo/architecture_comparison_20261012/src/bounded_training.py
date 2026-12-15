"""Exact minibatch gradients with memory bounded by a field-evaluation chunk.

Evaluate g on visited states and their allowed neighbours, form the path loss
as a function of these scalars, differentiate it, then replay the neural field
in chunks to apply the vector-Jacobian product. No exact reference is used.
"""
import torch
from neural_proposal import simulate

def encode(n):
    return (n.long() * (1 << torch.arange(n.shape[-1], device=n.device))).sum(-1)

def decode(ids, L, dtype):
    return ((ids[:,None] >> torch.arange(L,device=ids.device)) & 1).to(dtype)

class LazyFieldCache(torch.nn.Module):
    """Memoize ONLY states queried in a single frozen optimizer step, for L16."""
    def __init__(self, net, anchor, chunk=1024):
        super().__init__()
        self.net, self.anchor, self.chunk = net, anchor, chunk
        p = next(net.parameters())
        self.values = torch.full((1 << net.L,), float('nan'),device=p.device,dtype=p.dtype)
    @torch.no_grad()
    def forward(self, n, a_idx):
        ids = encode(n)
        missing = torch.unique(ids[torch.isnan(self.values[ids])])
        for piece in missing.split(self.chunk):
            x = decode(piece,self.net.L,self.values.dtype)
            ai = torch.full_like(piece,self.anchor)
            self.values[piece] = self.net(x,ai)
        return self.values[ids]

@torch.no_grad()
def sample_complete(net, rules, j, s, t, batch, device):
    cache = LazyFieldCache(net,j)
    path = simulate(cache,rules,torch.tensor(j,device=device),s,t,batch,device)
    if not torch.allclose(path['taus'].sum(0),torch.full_like(path['taus'].sum(0),t),atol=2e-4,rtol=0):
        raise RuntimeError('Incomplete trajectory; no truncated paths may enter training')
    return path

def bounded_backward(net, rules, path, j, s, objective, chunk=512):
    """Same sampled-path loss and gradient as the original full-graph scorer."""
    dtype = next(net.parameters()).dtype
    device = next(net.parameters()).device
    alive = path['alive'] & (path['taus'] > 0)
    visited = torch.unique(torch.cat((encode(path['states'][alive]),encode(path['x0']),encode(path['xT']))))
    x = decode(visited,rules.L,dtype)
    bare = rules.rates(x)
    allowed = bare > 0
    neighbours = visited[:,None] ^ (1 << torch.arange(rules.L,device=device))
    all_ids = torch.unique(torch.cat((visited,neighbours[allowed])))
    vi = torch.searchsorted(all_ids,visited)
    ni = torch.searchsorted(all_ids,neighbours[allowed])
    with torch.no_grad():
        g = torch.cat([net(decode(ids,rules.L,dtype),torch.full_like(ids,j)) for ids in all_ids.split(chunk)])
    g.requires_grad_(True)
    rate = bare[allowed] * torch.exp(g[ni]-g[vi[:,None].expand_as(bare)[allowed]]-s)
    rows = torch.arange(len(visited),device=device)[:,None].expand_as(bare)[allowed]
    escape = torch.zeros(len(visited),device=device,dtype=dtype).scatter_add(0,rows,rate)
    state_ids = encode(path['states'])
    # Every stored state occurs in visited, including final padded states.
    state_index = torch.searchsorted(visited,state_ids)
    integral = ((escape-bare.sum(-1))[state_index]*path['taus']*path['alive']).sum(0)
    start = torch.searchsorted(all_ids,encode(path['x0']))
    end = torch.searchsorted(all_ids,encode(path['xT']))
    F = g[end]-g[start]-integral
    logq = path['lp0'] - s*path['K'] + F
    if objective == 'reverse':
        loss = F.mean() + ((F.detach()-F.detach().mean())*logq).mean()
    elif objective == 'forward':
        loss = -(torch.softmax(-F.detach(),0)*logq).sum()
    else:
        raise ValueError(objective)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite path loss')
    cotangent, = torch.autograd.grad(loss,g)
    # Apply exactly the same dL/dg to each repeated occurrence of each state.
    for ids, cot in zip(all_ids.split(chunk),cotangent.split(chunk)):
        output = net(decode(ids,rules.L,dtype),torch.full_like(ids,j))
        (output*cot).sum().backward()
    return dict(loss=float(loss.detach()),F=F.detach(),unique_states=len(all_ids))
