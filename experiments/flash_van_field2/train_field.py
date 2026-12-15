#!/usr/bin/env python3
"""
Train one autoregressive Transformer on a set of anchors in the (K, B) plane
for the 2D Ising model in a field.

Differences from the zero-field trainer, and why:

  * The conditioning token indexes an anchor (K_k, B_k) instead of a
    temperature. Nothing else about the architecture changes -- that is the
    point: the same model supports a parameter manifold, not just an axis.
  * Z2 symmetrisation is OFF and is not even offered. At B != 0 the spin-flip
    symmetry is broken (S1(-s) = -S1(s)), so symmetrising would build in a
    wrong invariance. Zero-field runs of the paper used it as a variance
    reduction; the fact that the method works without it is a result, not a
    concession.
  * The loss is written directly in natural parameters:
        loss = < log q(s) - K S2(s) - B S1(s) >  ->  -log Z(K, B)
    with no reference to a physical energy or temperature.

Annealing: the same trick as the zero-field trainer, scaling (K, B) jointly by
a factor rising to 1, which keeps the target smooth early in training. Scaling
both together moves along a ray in the (K, B) plane and so anneals beta at
fixed h.
"""

import argparse
import math
import os
import time

import numpy as np
import torch

from hamiltonian_field import FieldIsingHamiltonian
from model_ising import IsingFlashARModelPatchMultiTemp, unpatch
from muon import get_optimizer
from utils import setup_seed, get_device, count_parameters, Logger, ensure_dir


def patchify(spins, L, patch_size=2):
    """Spins [B, L*L] in {-1,+1} -> patch tokens [B, (L/p)^2]."""
    p = patch_size
    b = (spins.view(-1, L, L) > 0).long()
    npr = L // p
    b = b.view(-1, npr, p, npr, p).permute(0, 1, 3, 2, 4).reshape(-1, npr * npr, p * p)
    weights = (2 ** torch.arange(p * p, device=spins.device)).long()
    return (b * weights).sum(-1)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--boundary", type=str, default="PBC", choices=["PBC", "OBC"])
    ap.add_argument("--anchors_file", type=str, required=True,
                    help="two columns: K B")
    ap.add_argument("--patch_size", type=int, default=2)
    ap.add_argument("--token_dim", type=int, default=64)
    ap.add_argument("--pos_dim", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--total_batch_size", type=int, default=2000)
    ap.add_argument("--num_steps", type=int, default=8000)
    ap.add_argument("--annealing_steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--optimizer", type=str, default="muon", choices=["adam", "muon"])
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--scheduler", action="store_true")
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--eta_min", type=float, default=1e-5)
    ap.add_argument("--eval_samples", type=int, default=20000)
    ap.add_argument("--eval_batch_size", type=int, default=2000)
    ap.add_argument("--print_step", type=int, default=50)
    ap.add_argument("--save_step", type=int, default=1000)
    ap.add_argument("--out_dir", type=str, default="out/field_L8")
    ap.add_argument("--cuda", type=int, default=5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    ensure_dir(os.path.join(args.out_dir, "x"))
    tag = f"FIELD_L{args.L}_{args.boundary}_seed{args.seed}"
    log = Logger(os.path.join(args.out_dir, tag)).log
    setup_seed(args.seed)
    device = get_device(args.cuda)

    anchors = np.atleast_2d(np.loadtxt(args.anchors_file))
    K_np, B_np = anchors[:, 0], anchors[:, 1]
    n_anchor = anchors.shape[0]
    K_all = torch.tensor(K_np, dtype=torch.float32, device=device)
    B_all = torch.tensor(B_np, dtype=torch.float32, device=device)

    ham = FieldIsingHamiltonian(args.L, device, args.boundary)
    N = args.L * args.L

    model = IsingFlashARModelPatchMultiTemp(
        L=args.L, beta_bins=n_anchor, M=2, patch_size=args.patch_size,
        token_dim=args.token_dim, pos_dim=args.pos_dim,
        n_layers=args.n_layers, n_heads=args.n_heads, device=str(device)).to(device)

    log(f"{tag}")
    log(f"L={args.L} N={N} boundary={args.boundary}  anchors={n_anchor}")
    log(f"K range [{K_np.min():.4f}, {K_np.max():.4f}]  "
        f"B range [{B_np.min():.4f}, {B_np.max():.4f}]")
    log(f"Z2 symmetrisation: OFF (broken by the field)")
    log(f"parameters: {count_parameters(model)}")

    params = [p for p in model.parameters() if p.requires_grad]
    # Same factory (and therefore the same Muon/AdamW parameter split) the
    # zero-field runs used, so hyperparameters carry over unchanged.
    opt = get_optimizer(args.optimizer, model, lr=args.lr, wd=0.0)

    sched = None
    if args.scheduler:
        def lr_fn(step):
            if step < args.warmup_steps:
                return (step + 1) / args.warmup_steps
            t = (step - args.warmup_steps) / max(1, args.num_steps - args.warmup_steps)
            floor = args.eta_min / args.lr
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    per_anchor = max(1, args.total_batch_size // n_anchor)
    batch = per_anchor * n_anchor
    idx = torch.arange(n_anchor, device=device).repeat_interleave(per_anchor)
    log(f"batch {batch} ({per_anchor} per anchor)\n")

    start = 0
    ckpt_dir = os.path.join(args.out_dir, f"{tag}_save")
    os.makedirs(ckpt_dir, exist_ok=True)
    if args.resume:
        cks = sorted([f for f in os.listdir(ckpt_dir) if f.endswith(".pt")],
                     key=lambda f: int(f.split("_")[-1].split(".")[0]))
        if cks:
            st = torch.load(os.path.join(ckpt_dir, cks[-1]), map_location=device)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            start = st["step"]
            if sched is not None:
                for _ in range(start):
                    sched.step()
            log(f"resumed from {cks[-1]} at step {start}")

    t0 = time.time()
    for step in range(start, args.num_steps):
        anneal = min(1.0, (step + 1) / args.annealing_steps) if args.annealing_steps else 1.0
        Kb = K_all[idx] * anneal
        Bb = B_all[idx] * anneal

        tokens = model.sample(batch, idx)
        logq = model.log_prob(tokens, idx)
        with torch.no_grad():
            spins = unpatch(tokens, args.L, args.patch_size).float() * 2 - 1
            S2, S1 = ham.stats(spins)
            target = Kb * S2 + Bb * S1
        per = logq - target
        # REINFORCE with a per-anchor baseline, summed over anchors -- the same
        # normalisation the zero-field trainer uses, so learning rates transfer.
        baseline = per.view(n_anchor, per_anchor).mean(1).repeat_interleave(per_anchor)
        adv = (per - baseline).detach()
        loss = (logq * adv).view(n_anchor, per_anchor).mean(1).sum()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
        opt.step()
        if sched is not None:
            sched.step()

        if (step + 1) % args.print_step == 0:
            with torch.no_grad():
                fn = (per / (K_all[idx] * anneal * N)).view(n_anchor, per_anchor).mean(1)
            el = time.time() - t0
            log(f"Step {step+1}/{args.num_steps}: obj={per.mean().item():.4f}, "
                f"f/N[min,max]=[{fn.min().item():.5f},{fn.max().item():.5f}], "
                f"anneal={anneal:.3f}, lr={opt.param_groups[0]['lr']:.2e}, "
                f"time={el:.1f}s, eta={(el/(step+1-start))*(args.num_steps-step-1)/3600:.2f}h")

        if (step + 1) % args.save_step == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "args": vars(args)},
                       os.path.join(ckpt_dir, f"{tag}_{step+1}.pt"))

    # ---- final evaluation: variational log Z per anchor ----
    log("\n" + "=" * 70)
    log("Final evaluation (variational free energy per anchor)")
    log("=" * 70)
    model.eval()
    rows = []
    with torch.no_grad():
        for k in range(n_anchor):
            vals = []
            got = 0
            while got < args.eval_samples:
                nb = min(args.eval_batch_size, args.eval_samples - got)
                ii = torch.full((nb,), k, dtype=torch.long, device=device)
                tok = model.sample(nb, ii)
                lq = model.log_prob(tok, ii)
                sp = unpatch(tok, args.L, args.patch_size).float() * 2 - 1
                S2, S1 = ham.stats(sp)
                vals.append(lq - (K_all[k] * S2 + B_all[k] * S1))
                got += nb
            v = torch.cat(vals)
            # variational upper bound on -log Z, and f = -logZ/(K N)
            neg_logZ = v.mean().item()
            std = v.std().item() / math.sqrt(v.numel())
            f = neg_logZ / (K_np[k] * N)
            rows.append([K_np[k], B_np[k], -neg_logZ, f, std,
                         abs(std / max(abs(neg_logZ), 1e-12))])
            log(f"K={K_np[k]:.4f} B={B_np[k]:+.4f}  logZ={-neg_logZ:.6f}  "
                f"f/N={f:.8f}  relSTD={rows[-1][5]:.3e}")

    np.savetxt(os.path.join(args.out_dir, f"{tag}_vfe.txt"), np.array(rows),
               header="K B logZ_var f_per_site std_logZ relSTD", fmt="%.10e")
    torch.save({"model": model.state_dict(), "args": vars(args),
                "anchors": anchors},
               os.path.join(args.out_dir, f"{tag}_final.pt"))
    log(f"\nFinal model saved to {os.path.join(args.out_dir, f'{tag}_final.pt')}")


if __name__ == "__main__":
    main()
