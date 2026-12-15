"""
Train one anchor-conditioned Transformer on the 3D Ising model.

Same objective as the paper, Eq. (7): a shared parameter set theta fits all K
anchor distributions jointly, gradients by REINFORCE with a per-anchor baseline.
The only 3D-specific pieces are the Hamiltonian's neighbour list and the p^3 patch
tokenisation; the loss, the conditioning token, and the optimiser are unchanged.

Z2 symmetrisation is available via --z2 for the zero-field case and must stay off
when B != 0.

Usage
    python train_ising3d.py --L 4 --anchors_file anchors_L4_pbc_ds1.txt \
        --num_steps 8000 --out_dir out/L4_pbc
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from hamiltonian_ising3d import Ising3DHamiltonian
from model_ising3d import Ising3DFlashARModelPatch, patchify3d, unpatch3d


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--boundary", type=str, default="PBC", choices=["PBC", "OBC"])
    ap.add_argument("--anchors_file", type=str, required=True,
                    help="one beta per line, or two columns 'K B' for the field case")
    ap.add_argument("--patch_size", type=int, default=2)
    ap.add_argument("--token_dim", type=int, default=64)
    ap.add_argument("--pos_dim", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--total_batch_size", type=int, default=2400)
    ap.add_argument("--num_steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--optimizer", type=str, default="adam", choices=["adam", "muon"])
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--anneal_steps", type=int, default=2000,
                    help="linear warmup of K from 0; 0 disables annealing")
    ap.add_argument("--z2", action="store_true",
                    help="Z2 symmetrise log q; only valid at zero field")
    ap.add_argument("--print_step", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_dir", type=str, required=True)
    return ap.parse_args()


def load_anchors(path):
    """Returns (K_arr, B_arr). A one-column file is read as zero field."""
    a = np.atleast_2d(np.loadtxt(path))
    if a.shape[0] == 1 and a.shape[1] > 2:
        a = a.T
    if a.shape[1] == 1:
        return a[:, 0].astype(np.float64), np.zeros(a.shape[0])
    return a[:, 0].astype(np.float64), a[:, 1].astype(np.float64)


def log_prob_z2(model, tokens, idx, L, patch_size, use_z2):
    """
    log q, optionally Z2 symmetrised as 0.5*(q(s) + q(-s)) in log space.

    Flipping every spin is a bitwise complement of the patch token, since a token is
    just the p^3 bits of its block.
    """
    lp = model.log_prob(tokens, idx)
    if not use_z2:
        return lp
    vocab = model.M
    lp_flip = model.log_prob((vocab - 1) - tokens, idx)
    return torch.logsumexp(torch.stack([lp, lp_flip]), dim=0) - np.log(2.0)


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)

    logf = open(os.path.join(a.out_dir, "train.log"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    K_np, B_np = load_anchors(a.anchors_file)
    n_anchor = len(K_np)
    if a.z2 and np.any(np.abs(B_np) > 0):
        raise ValueError("Z2 symmetrisation is invalid at nonzero field")

    ham = Ising3DHamiltonian(a.L, device, a.boundary)
    N = ham.n
    model = Ising3DFlashARModelPatch(
        L=a.L, beta_bins=n_anchor, M=2, patch_size=a.patch_size,
        token_dim=a.token_dim, pos_dim=a.pos_dim, n_layers=a.n_layers,
        n_heads=a.n_heads, device=a.device,
    ).to(device)

    n_param = sum(p.numel() for p in model.parameters())
    log(f"{ham}")
    log(f"L={a.L} N={N} tokens={model.n} vocab={model.M} params={n_param/1e6:.2f}M")
    log(f"anchors={n_anchor}  K range [{K_np.min():.4f}, {K_np.max():.4f}]  "
        f"field={'on' if np.any(B_np != 0) else 'off'}  z2={a.z2}")

    if a.optimizer == "muon":
        from muon import Muon
        opt = Muon(model.parameters(), lr=a.lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    K_t = torch.tensor(K_np, dtype=torch.float32, device=device)
    B_t = torch.tensor(B_np, dtype=torch.float32, device=device)

    per_anchor = max(1, a.total_batch_size // n_anchor)
    batch = per_anchor * n_anchor
    idx = torch.arange(n_anchor, device=device).repeat_interleave(per_anchor)
    log(f"batch {batch} ({per_anchor} per anchor), {a.num_steps} steps\n")

    t0 = time.time()
    for step in range(1, a.num_steps + 1):
        anneal = min(1.0, step / a.anneal_steps) if a.anneal_steps > 0 else 1.0

        model.train()
        with torch.no_grad():
            tokens = model.sample(batch, idx)
        logq = log_prob_z2(model, tokens, idx, a.L, a.patch_size, a.z2)

        with torch.no_grad():
            spins = unpatch3d(tokens, a.L, a.patch_size) * 2.0 - 1.0
            S2, S1 = ham.stats(spins)
            # loss per sample: log q - log p~ , with K annealed from 0
            per = logq - anneal * (K_t[idx] * S2 + B_t[idx] * S1)
            baseline = per.view(n_anchor, per_anchor).mean(1).repeat_interleave(per_anchor)
            adv = per - baseline

        loss = (logq * adv).view(n_anchor, per_anchor).mean(1).sum()

        opt.zero_grad()
        loss.backward()
        if a.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad)
        opt.step()

        if step % a.print_step == 0 or step == 1:
            with torch.no_grad():
                # variational -log Z per anchor (only meaningful once anneal == 1)
                vlz = -per.view(n_anchor, per_anchor).mean(1)
                mag = (S1 / N).view(n_anchor, per_anchor).mean(1)
            log(f"step {step:6d}  anneal={anneal:.3f}  loss={loss.item():+.4e}  "
                f"logZ_var[0]={vlz[0].item():.4f}  logZ_var[-1]={vlz[-1].item():.4f}  "
                f"|m|_mid={abs(mag[n_anchor//2].item()):.4f}  "
                f"{(time.time()-t0)/60:.1f}min")

    # ---- final per-anchor variational log Z, larger sample count ----
    log("\nFinal per-anchor variational log Z")
    model.eval()
    eval_per = 4000
    results = []
    with torch.no_grad():
        for k in range(n_anchor):
            kidx = torch.full((eval_per,), k, dtype=torch.long, device=device)
            tk = model.sample(eval_per, kidx)
            lq = log_prob_z2(model, tk, kidx, a.L, a.patch_size, a.z2)
            sp = unpatch3d(tk, a.L, a.patch_size) * 2.0 - 1.0
            S2, S1 = ham.stats(sp)
            elbo = -(lq - (K_t[k] * S2 + B_t[k] * S1)).mean().item()
            results.append(dict(K=float(K_np[k]), B=float(B_np[k]), logZ_var=elbo,
                                m=float((S1 / N).mean()), S2=float(S2.mean())))
            log(f"  anchor {k:3d}  K={K_np[k]:.4f} B={B_np[k]:+.4f}  "
                f"logZ_var={elbo:.6f}  m={results[-1]['m']:+.4f}")

    torch.save({"model": model.state_dict(), "args": vars(a),
                "K": K_np, "B": B_np}, os.path.join(a.out_dir, "model.pt"))
    with open(os.path.join(a.out_dir, "anchor_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    log(f"\ndone in {(time.time()-t0)/60:.1f} min -> {a.out_dir}")
    logf.close()


if __name__ == "__main__":
    main()
