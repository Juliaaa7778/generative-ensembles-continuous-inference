#!/usr/bin/env python3
"""
Is the XY variational gap an optimisation floor or an expressivity floor?

For each saved checkpoint, measure Var(beta E + log q) at a few anchors. This
variance IS the gap: KL(q||p) = Var/2 to leading order, and
dF/N = KL / (beta N). If the variance is still falling at step 12000 the run is
simply undertrained; if it has plateaued the head or the batch size is the limit.
"""
import argparse, glob, math, os
import numpy as np
import torch

from hamiltonian_xy import XYHamiltonian
from model_xy import XYARMultiTemp, ReflectionSymmetrized

p = argparse.ArgumentParser()
p.add_argument("--run_dir", default="out/xy_L16_main")
p.add_argument("--prefix", default="XY_L16_PBC_seed11")
p.add_argument("--device", default="cuda:5")
p.add_argument("--n_samples", type=int, default=4000)
p.add_argument("--batch", type=int, default=1000)
p.add_argument("--anchor_idx", type=int, nargs="+", default=[0, 8, 12, 19])
p.add_argument("--steps", type=int, nargs="+", default=None)
args = p.parse_args()

dev = torch.device(args.device)
final = f"{args.run_dir}/{args.prefix}_final.pt"
ck0 = torch.load(final, map_location="cpu", weights_only=False)
betas, cfg = list(ck0["betas"]), ck0["model_config"]
K = len(betas)

base = XYARMultiTemp(L=cfg["L"], beta_bins=K, n_mixture=cfg["n_mixture"],
                     token_dim=cfg["token_dim"], pos_dim=cfg["pos_dim"],
                     n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], device=str(dev))
model = ReflectionSymmetrized(base) if ck0.get("reflect", True) else base
ham = XYHamiltonian(L=cfg["L"], device=dev, J=ck0.get("J", 1.0))
N = ham.n


@torch.no_grad()
def measure(bi):
    beta = betas[bi]
    vals = []
    done = 0
    while done < args.n_samples:
        b = min(args.batch, args.n_samples - done)
        idx = torch.full((b,), bi, dtype=torch.long, device=dev)
        ang = model.sample(b, idx)
        lq = model.log_prob(ang, idx)
        E = ham.energy_from_free(ang)
        vals.append((beta * E + lq).double().cpu().numpy())
        done += b
    v = np.concatenate(vals)
    var = v.var()
    return dict(beta=beta, var=var, kl=var / 2, dF=var / 2 / (beta * N),
                stdF=math.sqrt(var) / (beta * N), F=v.mean() / (beta * N))


ckpts = []
for path in sorted(glob.glob(f"{args.run_dir}/{args.prefix}_save/*.state")):
    try:
        ckpts.append((int(os.path.basename(path)[:-6]), path))
    except ValueError:
        pass
ckpts.sort()
if args.steps:
    ckpts = [c for c in ckpts if c[0] in set(args.steps)]
ckpts.append((int(ck0.get("step", 12000)), final))

print(f"{args.n_samples} samples/anchor, anchors "
      f"{[f'{betas[i]:.3f}' for i in args.anchor_idx]}")
print(f"{'step':>7} " + " ".join(f"{'b=%.2f' % betas[i]:>26}" for i in args.anchor_idx))
print(f"{'':>7} " + " ".join(f"{'Var  KL  dF/N':>26}" for _ in args.anchor_idx))
hist = {i: [] for i in args.anchor_idx}
for step, path in ckpts:
    sd = torch.load(path, map_location=dev, weights_only=False)["model_state_dict"]
    base.load_state_dict(sd)
    base.eval()
    cells = []
    for i in args.anchor_idx:
        r = measure(i)
        hist[i].append((step, r["var"], r["dF"]))
        cells.append(f"{r['var']:7.4f} {r['kl']:6.4f} {r['dF']:8.2e}")
    print(f"{step:>7} " + " ".join(f"{c:>26}" for c in cells), flush=True)

print()
print("trend over the last third of training (Var ratio final/mid):")
for i in args.anchor_idx:
    h = hist[i]
    if len(h) >= 3:
        mid = h[len(h) // 2][1]
        print(f"  beta={betas[i]:.3f}: Var {mid:.4f} (step {h[len(h)//2][0]}) -> "
              f"{h[-1][1]:.4f} (step {h[-1][0]})   ratio {h[-1][1]/mid:.3f}")
