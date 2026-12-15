#!/usr/bin/env python3
"""
Train the multi-temperature XY anchor model.

Mirrors train_observables.py from the Ising experiments: a single Transformer
with a prepended beta token is trained jointly on K anchor temperatures by
minimising the ensemble-averaged variational free energy with a REINFORCE
gradient and a per-anchor baseline.

Differences from the Ising script, all forced by the model rather than chosen:
  * angles instead of spins -> mixture-von-Mises head (see model_xy.py);
  * reflection symmetrisation x -> -x replaces Z2 spin flip;
  * no beta annealing. The Ising runs anneal because the ordered phase at large
    beta is hard to reach from a random initialisation; for XY over
    beta in [0.4, 2.0] the target densities are comparatively smooth (the BKT
    transition has no latent heat and no symmetry breaking), and annealing was
    not needed for the loss to converge. Enable with --annealing_steps > 0.

Final evaluation reports the variational free energy only. Observables
(specific heat, magnetisation) are deliberately omitted: they are recovered
afterwards from the cached sample pool by reweighting, so computing them here
would duplicate work and lengthen the run.
"""

import argparse
import math
import os
import time
from typing import List, Tuple

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from hamiltonian_xy import XYHamiltonian
from model_xy import XYARMultiTemp, ReflectionSymmetrized
from muon import get_optimizer
from utils import Logger, CheckpointManager, count_parameters, ensure_dir, get_device, setup_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train multi-temperature XY AR model")
    p.add_argument("--L", type=int, default=16)
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--betas_file", type=str, default="out/xy_L16_anchors.txt")
    p.add_argument("--betas", type=float, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=11)

    p.add_argument("--n_mixture", type=int, default=8)
    p.add_argument("--token_dim", type=int, default=64)
    p.add_argument("--pos_dim", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=4)

    p.add_argument("--total_batch_size", type=int, default=1100)
    p.add_argument("--num_steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", type=str, default="muon", choices=["adam", "adamw", "muon"])
    p.add_argument("--clip_grad", type=float, default=1.0)
    p.add_argument("--annealing_steps", type=int, default=0)
    p.add_argument("--reflect", action="store_true", default=True)
    p.add_argument("--no_reflect", dest="reflect", action="store_false")
    p.add_argument("--per_anchor_norm", action="store_true", default=True,
                   help="normalise each anchor's REINFORCE advantage by its own "
                        "RMS so no single anchor dominates the shared trunk")
    p.add_argument("--no_per_anchor_norm", dest="per_anchor_norm",
                   action="store_false")

    p.add_argument("--scheduler", action="store_true")
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--eta_min", type=float, default=1e-5)

    p.add_argument("--eval_samples", type=int, default=20000)
    p.add_argument("--eval_batch_size", type=int, default=500)
    p.add_argument("--eval_interval", type=int, default=0)

    p.add_argument("--print_step", type=int, default=50)
    p.add_argument("--save_step", type=int, default=1000)
    p.add_argument("--fresh_lr", action="store_true",
                   help="On --resume, keep the model and optimizer moments but "
                        "start this run's LR schedule from step 0. Use when "
                        "extending a run whose cosine schedule already decayed "
                        "to eta_min.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the latest checkpoint in --out_dir if one "
                        "exists. Restores model, optimizer, RNG state and the LR "
                        "schedule position, so an interrupted run continues "
                        "instead of restarting.")
    p.add_argument("--out_dir", type=str, default="out/xy_L16_train")
    p.add_argument("--cuda", type=int, default=7)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def annealing_factor(step: int, total: int) -> float:
    """Linear ramp of beta from 0 to its target value (off when total == 0)."""
    if total <= 0:
        return 1.0
    return min(step / total, 1.0)


def train_step(model, ham, opt, betas_t, per_anchor, scheduler, clip_grad, af,
               per_anchor_norm=True):
    model.train()
    K = betas_t.numel()
    device = betas_t.device
    beta_idx = torch.arange(K, device=device).repeat_interleave(per_anchor)
    B = beta_idx.numel()
    cur_betas = betas_t[beta_idx] * af

    with torch.no_grad():
        angles = model.sample(B, beta_idx)
        E = ham.energy_from_free(angles)

    log_q = model.log_prob(angles, beta_idx)

    with torch.no_grad():
        # variational free energy per sample: beta E + log q
        per_sample = cur_betas * E + log_q
        baseline = per_sample.view(K, per_anchor).mean(dim=1, keepdim=True)
        adv = per_sample - baseline.repeat_interleave(per_anchor)

    # Per-anchor gradient normalisation. Without it the summed REINFORCE loss is
    # dominated by whichever anchor currently has the largest Var(beta E + log q)
    # -- at beta = 0.4 that is ~100x the value at beta = 2.0 early in training --
    # so the shared trunk spends its capacity on the hot end while the cold
    # anchors converge an order of magnitude more slowly. Dividing each anchor's
    # advantage by its own RMS equalises the pull without changing the fixed
    # point of any individual anchor's objective.
    if per_anchor_norm:
        scale = adv.view(K, per_anchor).pow(2).mean(dim=1, keepdim=True).sqrt()
        adv = (adv.view(K, per_anchor) / scale.clamp_min(1e-8)).view(-1)

    loss = (log_q * adv).view(K, per_anchor).mean(dim=1).sum()

    opt.zero_grad()
    loss.backward()
    if clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"]], clip_grad)
    opt.step()
    if scheduler is not None:
        scheduler.step()

    with torch.no_grad():
        n = ham.n
        E_pa = E.view(K, per_anchor).mean(dim=1) / n
        F_pa = (per_sample.view(K, per_anchor).mean(dim=1)
                / (betas_t * max(af, 1e-12)) / n)
        # Var(beta E + log q) per anchor. This is the quantity that matters:
        # KL(q||p) = Var/2 to leading order, so the bound gap in F/N units is
        # Var / (2 beta N). Logging it makes "is the run converged" answerable
        # from the log instead of a post-hoc checkpoint sweep.
        var_pa = per_sample.view(K, per_anchor).var(dim=1)
        gap_pa = var_pa / (2.0 * betas_t * max(af, 1e-12) * n)
    return (loss.item(), E_pa.cpu().numpy(), F_pa.cpu().numpy(),
            var_pa.cpu().numpy(), gap_pa.cpu().numpy())


@torch.no_grad()
def evaluate_vfe(model, ham, beta, beta_idx, batch_size, n_samples) -> Tuple[float, float]:
    """
    Variational free energy per site, F/N = <E + log q / beta> / N.

    The spread of the per-sample values is the quantity VaTD reports as the STD
    of its free-energy estimate: for a perfectly trained model the estimator is
    constant in x, so its standard deviation measures the mismatch to the
    Boltzmann distribution.
    """
    model.eval()
    device = torch.device(model.model.device if hasattr(model, "model") else model.device)
    n = ham.n
    s, s2, cnt = 0.0, 0.0, 0
    done = 0
    while done < n_samples:
        b = min(batch_size, n_samples - done)
        idx = torch.full((b,), beta_idx, dtype=torch.long, device=device)
        angles = model.sample(b, idx)
        log_q = model.log_prob(angles, idx)
        E = ham.energy_from_free(angles)
        f = ((E + log_q / beta) / n).double()
        s += f.sum().item()
        s2 += (f ** 2).sum().item()
        cnt += b
        done += b
    mean = s / cnt
    var = max(s2 / cnt - mean ** 2, 0.0)
    return mean, math.sqrt(var)


def main():
    args = parse_args()
    seed = setup_seed(args.seed)
    device = get_device(args.cuda)

    if args.betas is not None:
        betas = sorted(float(b) for b in args.betas)
    else:
        betas = sorted(float(x) for x in np.loadtxt(args.betas_file).reshape(-1))
    K = len(betas)
    per_anchor = max(args.total_batch_size // K, 1)

    out_base = f"{args.out_dir}/XY_L{args.L}_PBC_seed{seed}"
    ensure_dir(out_base + ".log")
    logger = Logger(out_base)
    ckpt = CheckpointManager(out_base, args.save_step)

    ham = XYHamiltonian(L=args.L, device=device, J=args.J)
    logger.log(f"2D XY multi-temperature training")
    logger.log(f"L={args.L}, N={args.L**2}, n_free={ham.n_free}, J={args.J}, PBC")
    logger.log(f"Hamiltonian: {ham}")
    logger.log(f"Anchors: K={K} from {args.betas_file if args.betas is None else 'CLI'}")
    logger.log(f"  {np.array2string(np.array(betas), precision=4, max_line_width=200)}")
    logger.log(f"total_batch_size={args.total_batch_size} -> per_anchor={per_anchor} "
               f"(effective batch {per_anchor * K})")
    logger.log(f"Reflection symmetry (x -> -x): {'ENABLED' if args.reflect else 'disabled'}")
    logger.log(f"Beta annealing: {'off' if args.annealing_steps <= 0 else f'linear over {args.annealing_steps} steps'}")
    logger.log(f"Eval: free energy only ({args.eval_samples} samples/anchor); "
               f"observables come from the cached pool downstream")
    logger.log(f"Device: {device}, seed={seed}")

    base = XYARMultiTemp(
        L=args.L, beta_bins=K, n_mixture=args.n_mixture,
        token_dim=args.token_dim, pos_dim=args.pos_dim,
        n_layers=args.n_layers, n_heads=args.n_heads, device=str(device))
    model = ReflectionSymmetrized(base) if args.reflect else base
    logger.log(f"Model: AR Transformer + {args.n_mixture}-component von Mises head")
    n_params = count_parameters(base)
    logger.log(f"Parameters: {n_params:,}")

    opt = get_optimizer(args.optimizer, base, lr=args.lr)
    scheduler = None
    if args.scheduler:
        warm = LinearLR(opt, start_factor=1e-2, total_iters=args.warmup_steps)
        cos = CosineAnnealingLR(opt, T_max=max(args.num_steps - args.warmup_steps, 1),
                                eta_min=args.eta_min)
        scheduler = SequentialLR(opt, schedulers=[warm, cos], milestones=[args.warmup_steps])
        logger.log(f"Scheduler: warmup({args.warmup_steps}) + cosine(eta_min={args.eta_min})")
    logger.log(f"Optimizer: {args.optimizer}, lr={args.lr}")

    # ---- optional resume ----
    start_step = 0
    if args.resume:
        # Deliberately not CheckpointManager.get_last_checkpoint_step(): that
        # returns -1 when save_step == 0, which would silently ignore existing
        # checkpoints and restart from scratch.
        import glob as _glob
        found = []
        for _p in _glob.glob(f"{out_base}_save/*.state"):
            try:
                found.append(int(os.path.basename(_p)[:-len(".state")]))
            except ValueError:
                continue
        last = max(found) if found else -1
        if last > 0:
            state = torch.load(f"{out_base}_save/{last}.state", map_location=device,
                               weights_only=False)
            # Validate the anchor set *before* touching the model, so a mismatch
            # reports the real cause instead of a state_dict shape error.
            ck_betas = list(state.get("betas") or [])
            if ck_betas and [round(b, 9) for b in ck_betas] != [round(b, 9) for b in betas]:
                raise RuntimeError(
                    f"checkpoint at step {last} was trained on {len(ck_betas)} anchors "
                    f"that differ from the {len(betas)} requested; refusing to resume. "
                    f"Use a fresh --out_dir instead.")
            base.load_state_dict(state["model_state_dict"])
            # Replay the LR schedule BEFORE restoring the optimizer state,
            # unless --fresh_lr asks for this run's schedule to start at step 0.
            # SequentialLR multiplies the current group lr on each step(), so
            # replaying after the load would compound the checkpoint's lr
            # (measured: 6.7e-4 -> 4.5e-2 at step 1000). Replaying first lets
            # the optimizer state_dict supply the authoritative lr.
            if scheduler is not None and not args.fresh_lr:
                for _ in range(last):
                    scheduler.step()
            if "optimizer_state_dict" in state and not args.fresh_lr:
                opt.load_state_dict(state["optimizer_state_dict"])
            elif "optimizer_state_dict" in state:
                # Restore only the momentum/second-moment buffers, not the lr.
                # A checkpoint written at the end of a cosine schedule carries
                # lr = eta_min; loading it verbatim makes an extended run take
                # ~1e-5 steps forever and the variance stops falling. With
                # --fresh_lr the new schedule from this invocation wins.
                sd = state["optimizer_state_dict"]
                cur = opt.state_dict()
                sd["param_groups"] = cur["param_groups"]
                opt.load_state_dict(sd)
                logger.log("  --fresh_lr: kept optimizer moments, reset LR to the "
                           "schedule of THIS run")
            if "torch_rng_state" in state:
                torch.set_rng_state(state["torch_rng_state"].cpu())
            if "cuda_rng_state" in state:
                torch.cuda.set_rng_state(state["cuda_rng_state"].cpu(), device)
            if "numpy_rng_state" in state:
                np.random.set_state(state["numpy_rng_state"])
            if "torch_rng_state" not in state:
                logger.log("  note: checkpoint has no saved RNG state (written by an "
                           "older run); resuming with a fresh RNG stream")
            start_step = last
            logger.log(f"RESUMED from checkpoint at step {last} "
                       f"(lr now {opt.param_groups[0]['lr']:.3e})")
        else:
            logger.log("--resume given but no checkpoint found; starting from scratch")

    logger.log("")
    logger.log(f"Starting training from step {start_step + 1}...")
    logger.log("-" * 70)

    betas_t = torch.tensor(betas, dtype=torch.float32, device=device)
    t0 = time.time()
    steps_done = 0
    for step in range(start_step + 1, args.num_steps + 1):
        steps_done += 1
        af = annealing_factor(step, args.annealing_steps)
        loss, E_pa, F_pa, var_pa, gap_pa = train_step(
            model, ham, opt, betas_t, per_anchor, scheduler, args.clip_grad, af,
            per_anchor_norm=args.per_anchor_norm)

        if step % args.print_step == 0:
            el = time.time() - t0
            lr_now = opt.param_groups[0]["lr"]
            logger.log(f"Step {step}/{args.num_steps}: loss={loss:.4f}, "
                       f"F/N[min,max]=[{F_pa.min():.5f},{F_pa.max():.5f}], "
                       f"Var[med,max]=[{np.median(var_pa):.4f},{var_pa.max():.4f}], "
                       f"gapF/N[med,max]=[{np.median(gap_pa):.2e},{gap_pa.max():.2e}], "
                       f"anneal={af:.3f}, lr={lr_now:.2e}, "
                       f"time={el:.1f}s, "
                       f"eta={el/max(steps_done,1)*(args.num_steps-step)/3600:.2f}h")
            if args.verbose:
                for b, e, f, v, g in zip(betas, E_pa, F_pa, var_pa, gap_pa):
                    logger.log(f"    beta={b:.4f}: E/N={e:+.6f}  F/N={f:+.6f}  "
                               f"Var={v:.4f}  gap={g:.2e}")

        if args.eval_interval > 0 and step % args.eval_interval == 0:
            for i, b in enumerate(betas):
                m, sd = evaluate_vfe(model, ham, b, i, args.eval_batch_size, 2000)
                logger.log(f"[Eval@{step}] beta={b:.4f} F/N={m:.6f} STD={sd:.6f}")

        if args.save_step > 0 and step % args.save_step == 0:
            ckpt.save(step, base, opt, extra={
                "betas": betas,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device),
                "numpy_rng_state": np.random.get_state(),
            })

    logger.log("")
    logger.log("Training completed")
    logger.log("")

    # ---- final evaluation: free energy only ----
    logger.log("=" * 70)
    logger.log("Final evaluation (variational free energy per anchor)")
    logger.log("=" * 70)
    results = []
    for i, b in enumerate(betas):
        mean, std = evaluate_vfe(model, ham, b, i, args.eval_batch_size, args.eval_samples)
        rel_std = abs(std / mean) if mean != 0 else float("nan")
        results.append((b, mean, std, rel_std))
        logger.log(f"beta={b:.4f}  F/N={mean:+.8f}  STD={std:.8f}  relSTD={rel_std:.3e}")

    vfe_path = f"{out_base}_vfe.txt"
    with open(vfe_path, "w") as fh:
        fh.write("# beta F_per_site STD relative_STD\n")
        for b, m, s, r in results:
            fh.write(f"{b:.6f} {m:.10f} {s:.10f} {r:.6e}\n")
    logger.log(f"VFE saved -> {vfe_path}")

    final_path = f"{out_base}_final.pt"
    torch.save({
        "model_state_dict": base.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "betas": betas,
        "step": args.num_steps,
        "reflect": args.reflect,
        "model_config": {
            "L": args.L, "n_mixture": args.n_mixture, "token_dim": args.token_dim,
            "pos_dim": args.pos_dim, "n_layers": args.n_layers, "n_heads": args.n_heads,
        },
        "J": args.J,
        "boundary": "PBC",
    }, final_path)
    logger.log(f"Final model saved to {final_path}")

    with open(f"{out_base}_summary.txt", "w") as fh:
        fh.write("2D XY Model Multi-Temperature Training Summary\n")
        fh.write("=" * 70 + "\n")
        fh.write(f"L = {args.L}\nN = {args.L**2}\nn_free = {ham.n_free}\n")
        fh.write(f"J = {args.J}\nBoundary = PBC (first angle pinned)\n")
        fh.write(f"Number of anchors = {K}\nAnchors = {betas}\n")
        fh.write(f"n_mixture = {args.n_mixture}\n")
        fh.write(f"total_batch_size = {args.total_batch_size} (per anchor {per_anchor})\n")
        fh.write(f"Training steps = {args.num_steps}\nSeed = {seed}\n")
        fh.write(f"Reflection symmetry = {args.reflect}\n")
        fh.write(f"Parameters = {n_params}\n\n")
        fh.write(f"{'beta':<10} {'F/N':<16} {'STD':<16} {'relSTD':<12}\n")
        fh.write("-" * 60 + "\n")
        for b, m, s, r in results:
            fh.write(f"{b:<10.4f} {m:<16.8f} {s:<16.8f} {r:<12.4e}\n")
    logger.log("Summary saved")


if __name__ == "__main__":
    main()
