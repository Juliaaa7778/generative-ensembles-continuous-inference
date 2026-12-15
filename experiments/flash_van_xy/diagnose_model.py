#!/usr/bin/env python3
"""
Model-side diagnostics for the XY run.

Checks, in order of how badly each would poison the estimator:

  A. sampling path vs log_prob path. `sample()` uses flash_attn_with_kvcache in
     fp16; `log_prob()` uses flash_attn_func over the full sequence, also fp16.
     If the two disagree numerically, samples are NOT drawn from the density
     whose log-density we evaluate, so every importance weight is wrong and no
     amount of training fixes the free energy.
  B. normalisation of the von Mises mixture head.
  C. how much of the fp16 attention shows up in log q.
  D. size of the residual KL at the anchors (what training could still buy).
"""
import argparse
import math
import numpy as np
import torch

from hamiltonian_xy import XYHamiltonian
from model_xy import XYARMultiTemp, ReflectionSymmetrized

p = argparse.ArgumentParser()
p.add_argument("--model_path", default="out/xy_L16_main/XY_L16_PBC_seed11_final.pt")
p.add_argument("--device", default="cuda:7")
p.add_argument("--batch", type=int, default=256)
args = p.parse_args()

dev = torch.device(args.device)
ck = torch.load(args.model_path, map_location=dev, weights_only=False)
betas = list(ck["betas"]); cfg = ck["model_config"]
base = XYARMultiTemp(L=cfg["L"], beta_bins=len(betas), n_mixture=cfg["n_mixture"],
                     token_dim=cfg["token_dim"], pos_dim=cfg["pos_dim"],
                     n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], device=str(dev))
base.load_state_dict(ck["model_state_dict"]); base.eval()
model = ReflectionSymmetrized(base) if ck.get("reflect", True) else base
ham = XYHamiltonian(L=cfg["L"], device=dev, J=ck.get("J", 1.0))
K = len(betas)
print(f"L={cfg['L']} K={K} n_mix={cfg['n_mixture']} layers={cfg['n_layers']} "
      f"d_model={base.d_model} n_free={base.n_free}")

torch.manual_seed(0)
B = args.batch

print("\n" + "=" * 72)
print("A. KV-cache sampling path  vs  full-sequence log_prob path")
print("   (compares the mixture parameters the two paths produce for the SAME x)")
for bi in (0, K // 2, K - 1):
    idx = torch.full((B,), bi, dtype=torch.long, device=dev)
    with torch.no_grad():
        ang = base.sample(B, idx)                       # cached fp16 path
        # full-sequence path parameters
        h_full = base.transformer(base._build_sequence(ang, idx))
        lw_f, mu_f, ka_f = base._mixture_params(h_full)
        # replay the cached path, recording its parameters
        H, D = base.n_heads, base.d_model // base.n_heads
        kc = [torch.zeros(B, base.n_free + 1, H, D, device=dev, dtype=base.dtype)
              for _ in range(base.n_layers)]
        vc = [torch.zeros_like(t) for t in kc]
        sl = torch.zeros(B, dtype=torch.int32, device=dev)
        tok = base.wbe(idx).unsqueeze(1)
        lw_c = torch.empty_like(lw_f); mu_c = torch.empty_like(mu_f); ka_c = torch.empty_like(ka_f)
        for i in range(base.n_free):
            pos = base.pos_emb(torch.tensor([i], device=dev)).unsqueeze(0).expand(B, -1, -1)
            h = base._step_with_cache(torch.cat([tok, pos], dim=-1), kc, vc, sl)
            sl += 1
            a, b_, c_ = base._mixture_params(h.squeeze(1))
            lw_c[:, i] = a; mu_c[:, i] = b_; ka_c[:, i] = c_
            tok = base._angle_token(ang[:, i]).unsqueeze(1)

        from von_mises import log_von_mises
        lp_full = torch.logsumexp(lw_f + log_von_mises(ang.unsqueeze(-1), mu_f, ka_f), -1).sum(-1)
        lp_cach = torch.logsumexp(lw_c + log_von_mises(ang.unsqueeze(-1), mu_c, ka_c), -1).sum(-1)
        d_lp = (lp_full - lp_cach)
        beta = betas[bi]
        print(f"  beta={beta:.3f}: max|dmu|={(mu_f-mu_c).abs().max():.3e} "
              f"max|dkappa|={(ka_f-ka_c).abs().max():.3e}")
        print(f"            d log q  per config: mean {d_lp.mean():+.4f}  std {d_lp.std():.4f} "
              f"max|.| {d_lp.abs().max():.4f}")
        print(f"            -> in F/N units (d log q / (beta N)): "
              f"{(d_lp.abs().mean()/(beta*ham.n)).item():.3e} relative to |F/N|~2-5")

print("\n" + "=" * 72)
print("B. normalisation of the conditional density (numerical integration)")
with torch.no_grad():
    idx = torch.full((8,), K // 2, dtype=torch.long, device=dev)
    ang = base.sample(8, idx)
    h = base.transformer(base._build_sequence(ang, idx))
    lw, mu, ka = base._mixture_params(h)
    grid = torch.linspace(-math.pi, math.pi, 20001, device=dev)
    from von_mises import log_von_mises
    for site in (0, base.n_free // 2, base.n_free - 1):
        d = torch.logsumexp(lw[0, site] + log_von_mises(grid[:, None], mu[0, site], ka[0, site]), -1)
        integ = torch.trapz(d.exp(), grid).item()
        print(f"  site {site:4d}: integral = {integ:.10f}  (kappa range "
              f"{ka[0,site].min():.2f}..{ka[0,site].max():.2f})")

print("\n" + "=" * 72)
print("C. fp16 attention: same log_prob recomputed with fp32 attention")
import attention as _att
with torch.no_grad():
    idx = torch.full((B,), K // 2, dtype=torch.long, device=dev)
    ang = base.sample(B, idx)
    lp16 = base.log_prob(ang, idx)
    _att.FLASH_ATTN_AVAILABLE = False       # forces the fp32 fallback path
    lp32 = base.log_prob(ang, idx)
    _att.FLASH_ATTN_AVAILABLE = True
    d = lp16 - lp32
    beta = betas[K // 2]
    print(f"  d log q: mean {d.mean():+.4f} std {d.std():.4f} max|.| {d.abs().max():.4f}")
    print(f"  -> systematic shift in F/N: {abs(d.mean().item())/(beta*ham.n):.3e}")
    print(f"     (a mean shift of dlogq biases log Z by exactly that amount)")

print("\n" + "=" * 72)
print("D. residual KL at the anchors: KL(q||p) = beta(F_var - F_true) N")
print("   estimated from the variance of the per-sample estimator")
vfe = np.loadtxt("out/xy_L16_main/XY_L16_PBC_seed11_vfe.txt")
for b, F, sd, _ in vfe[[0, 5, 8, 12, 19]]:
    var = (b * ham.n * sd) ** 2
    print(f"  beta={b:.3f}: Var(beta E + log q) = {var:8.3f} nats^2 "
          f"-> KL ~ {var/2:7.3f} nats -> dF/N ~ {var/2/(b*ham.n):.3e}")
print("  (Ising L16 for comparison: std(F/N)~2.5e-5 at beta=1 -> Var~4e-2 -> "
      "dF/N~1e-7)")
