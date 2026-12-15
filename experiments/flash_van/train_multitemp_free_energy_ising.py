#!/usr/bin/env python3
"""
Train FlashARModel on 2D Ising model to learn the Boltzmann distribution.
(Multi-temperature version with improved LINEAR annealing)

This example demonstrates how to use variational autoregressive networks
to learn the Boltzmann distribution of the 2D Ising model at multiple
inverse temperatures (beta) with linear temperature annealing.

The variational free energy is minimized using the REINFORCE estimator:
    F_var = <E>_q + T * <log q>_q

where q is the distribution parameterized by the neural network.

Key improvements:
- Three-phase annealing: fast warmup → critical lingering → slow cooldown
- Phase 1 (0-20%):  factor 0→0.35, quick traverse of high-T disordered phase
- Phase 2 (20-70%): factor 0.35→0.55, slow critical wandering around β_c≈0.44
- Phase 3 (70-100%):factor 0.55→1.0, gradual low-T hardening
- Better handling of mode collapse in low-temperature regime

Usage:
    python train_multitemp_free_energy_ising_improved.py --L 32 --annealing_steps 8000 --warmup_steps 2000 --cuda 0
"""
import argparse
import time
from typing import Optional, Tuple, List
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from hamiltonian_ising import IsingHamiltonian
from model_ising import IsingFlashARModelPatchMultiTemp, unpatch
from muon import get_optimizer
from utils import (
    Logger,
    CheckpointManager,
    count_parameters,
    ensure_dir,
    get_device,
    setup_seed,
)

# Default beta values (can be overridden by command line arguments)
DEFAULT_BETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

def beta_to_idx(beta: float, betas: List[float]) -> int:
    """Convert beta value to index."""
    return betas.index(beta)

def idx_to_beta(idx: int, betas: List[float]) -> float:
    """Convert index to beta value."""
    return betas[idx]

def get_focused_critical_annealing_factor(step: int, total_steps: int) -> float:
    """
    Three-phase annealing strategy optimized for critical region near β_c ≈ 0.44.

    The key insight: the model must spend enough time near the critical point
    to build up a proper superposition of "all up" and "all down" states before
    the free-energy barrier becomes too large at low temperatures.

    Phase 1 — Fast warmup (0–20% steps):
        factor: 0.0 → 0.35
        High-T disordered phase, easy for the network to learn, pass through quickly.

    Phase 2 — Critical wandering (20–70% steps):  ⭐ Core region
        factor: 0.35 → 0.55
        Covers β_c ≈ 0.44 (for β=1.0: effective β = factor × 1.0).
        The network must establish the coexistence ("superposition") of the
        two ordered phases here. 50% of total training time is allocated.

    Phase 3 — Low-T hardening (70–100% steps):
        factor: 0.55 → 1.0
        The barrier is already formed; slowly converge to full coupling.

    Args:
        step: Current training step (1-indexed).
        total_steps: Total number of annealing steps.

    Returns:
        Annealing factor in [0, 1].
    """
    if total_steps <= 0:
        return 1.0

    progress = min(step / total_steps, 1.0)

    # Phase 1: fast warmup (0% – 20% steps), factor: 0.0 → 0.35
    if progress < 0.2:
        return 0.35 * (progress / 0.2)

    # Phase 2: critical wandering (20% – 70% steps), factor: 0.35 → 0.55
    elif progress < 0.7:
        ratio = (progress - 0.2) / 0.5
        return 0.35 + (0.55 - 0.35) * ratio

    # Phase 3: low-T hardening (70% – 100% steps), factor: 0.55 → 1.0
    else:
        ratio = (progress - 0.7) / 0.3
        return 0.55 + (1.0 - 0.55) * ratio

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train FlashARModel on Ising model for Boltzmann distribution (Multi-temperature)"
    )

    # System parameters
    parser.add_argument("--L", type=int, default=32, help="Number of spins")
    parser.add_argument("--boundary", type=str, default="OBC", choices=["OBC", "PBC"],
                        help="Boundary condition (OBC: open, PBC: periodic)")
    parser.add_argument("--betas", type=float, nargs='+', default=None, help="List of inverse temperatures to train (default: 0.1 to 1.0)")
    parser.add_argument("--annealing_steps", type=int, default=10000, 
                        help="Number of steps to complete THREE-PHASE CRITICAL annealing (0 to disable, recommended: 5000-8000 for 2M params)")
    parser.add_argument("--seed", type=int, default=7, help="Random seed (0 for random)")

    # Model parameters
    parser.add_argument("--patch_size", type=int, default=2, help="Patch size (1 for no patching, >1 for patched model)")
    parser.add_argument("--token_dim", type=int, default=64, help="Token embedding dimension")
    parser.add_argument("--pos_dim", type=int, default=256, help="Positional embedding dimension")
    parser.add_argument("--n_layers", type=int, default=2, help="Number of transformer layers")
    parser.add_argument("--n_heads", type=int, default=4, help="Number of attention heads")

    # Training parameters
    parser.add_argument("--samples_per_temp", type=int, default=200, 
                        help="Samples per temperature per step")
    parser.add_argument("--num_steps", type=int, default=10000, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--optimizer", type=str, default="muon", choices=["adam", "adamw", "muon"])
    parser.add_argument("--clip_grad", type=float, default=1.0, help="Gradient clipping (0 to disable)")

    # Scheduler parameters
    parser.add_argument("--scheduler", action="store_true", help="Enable learning rate scheduler")
    parser.add_argument("--warmup_steps", type=int, default=2000, 
                        help="Warmup steps for scheduler (recommended: 2000-3000 for large models)")
    parser.add_argument("--eta_min", type=float, default=1e-5, help="Minimum learning rate for cosine annealing")

    # Evaluation parameters
    parser.add_argument("--eval_interval", type=int, default=0, 
                        help="Steps between evaluations (0 to disable)")
    parser.add_argument("--eval_samples", type=int, default=100000, 
                        help="Number of samples for evaluation")
    
    # Output parameters
    parser.add_argument("--print_step", type=int, default=100, help="Print interval")
    parser.add_argument("--save_step", type=int, default=1000, help="Checkpoint save interval")
    parser.add_argument("--out_dir", type=str, default="out/ising_multitemp_free_energy", help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    # Device
    parser.add_argument("--cuda", type=int, default=0, help="CUDA device ID (-1 for CPU)")

    return parser.parse_args()


def train_step_multitemp(
    model: IsingFlashARModelPatchMultiTemp,
    hamiltonian: IsingHamiltonian,
    optimizer: torch.optim.Optimizer,
    betas: List[float],
    samples_per_temp: int,
    L: int,
    patch_size: int,
    annealing_factor: float = 1.0,
    clip_grad: float = 0.0,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> Tuple[float, dict]:
    
    """
    Perform a single training step for multiple temperatures simultaneously.

    Args:
        model: The autoregressive model
        hamiltonian: Ising Hamiltonian instance
        optimizer: Optimizer
        betas: List of inverse temperatures
        samples_per_temp: Number of samples per temperature
        L: Lattice linear dimension
        patch_size: Patch size (1 for no patching)
        annealing_factor: Annealing factor (1.0 for no annealing)
        clip_grad: Gradient clipping value (0 to disable)
        scheduler: Optional learning rate scheduler

    Returns:
        Tuple of (total_loss, stats_dict)
    """
    model.train()
    device = next(model.parameters()).device
    n = hamiltonian.n
    num_temps = len(betas)
    total_batch_size = samples_per_temp * num_temps

    # Create beta indices: [0,0,...,0, 1,1,...,1, ..., num_temps-1,...]
    beta_indices = torch.arange(num_temps, device=device).repeat_interleave(samples_per_temp)

    # Apply LINEAR annealing
    # annealing_factor goes from 0.0 -> 1.0 over annealing_steps
    # effective_beta = beta * annealing_factor (starts from 0, increases to beta)
    betas_tensor = torch.tensor(betas, dtype=torch.float32, device=device)
    current_betas = betas_tensor[beta_indices] * annealing_factor

    # Sample from the model
    with torch.no_grad():
        samples = model.sample(total_batch_size, beta_indices)

    # Compute log probabilities (with gradients)
    log_prob = model.log_prob(samples, beta_indices)

    # Compute energy (no gradients needed)
    with torch.no_grad():
        if patch_size > 1:
            # Convert patched samples to spins {-1, +1}
            spins = unpatch(samples, L, patch_size=patch_size) * 2.0 - 1.0
            energy = hamiltonian.energy(spins)
        else:
            spins = samples * 2.0 - 1.0
            energy = hamiltonian.energy(spins)

        # Variational free energy per sample: beta * E + log(q)
        # 训练时：beta * E + log q = beta * F_var（最小化等价于最小化 F_var）
        per_sample_loss = current_betas * energy + log_prob

        # Reshape to [num_temps, samples_per_temp] for per-temperature baseline
        reshaped_loss = per_sample_loss.view(num_temps, samples_per_temp)
        baseline = reshaped_loss.mean(dim=1, keepdim=True)  # [num_temps, 1]

        # Advantages with per-temperature baseline
        advantages = per_sample_loss - baseline.repeat_interleave(samples_per_temp)

    # REINFORCE loss: sum over all temperatures
    loss_per_temp = (log_prob * advantages).view(num_temps, samples_per_temp).mean(dim=1)
    loss_reinforce = loss_per_temp.sum()

    # Backward pass
    optimizer.zero_grad()
    loss_reinforce.backward()

    if clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

    optimizer.step()

    # Step the scheduler if provided
    if scheduler is not None:
        scheduler.step()

    # Compute statistics for logging
    with torch.no_grad():
        stats = {}
        for i, beta in enumerate(betas):
            temp_mask = beta_indices == i
            temp_energy = energy[temp_mask].mean().item() / n
            temp_loss = per_sample_loss[temp_mask].mean().item()

            # Calculate free energy (only meaningful when annealing_factor > 0)
            if annealing_factor > 1e-6:
                temp_free_energy = temp_loss / (beta * annealing_factor) / n
            else:
                temp_free_energy = float('nan')
            
            stats[f"E_{beta:.2f}"] = temp_energy
            stats[f"F_{beta:.2f}"] = temp_free_energy
            stats[f"current_beta_{beta:.2f}"] = (beta * annealing_factor)

    return loss_reinforce.item(), stats

@torch.no_grad()
def evaluate_vfe(
    model: IsingFlashARModelPatchMultiTemp,
    hamiltonian: IsingHamiltonian,
    L: int,
    patch_size: int,
    beta: float,
    beta_idx: int,
    batch_size: int,
    n_samples: int = 100000,
) -> Tuple[float, float]:
    """
    Evaluate variational free energy for a specific temperature.

    Args:
        model: The autoregressive model
        hamiltonian: Ising Hamiltonian instance
        L: Lattice linear dimension
        patch_size: Patch size (1 for no patching)
        beta: Inverse temperature
        beta_idx: Beta index
        batch_size: Batch size for sampling
        n_samples: Total number of samples

    Returns:
        Tuple of (mean_free_energy_per_spin, std_free_energy_per_spin)
    """
    model.eval()
    device = next(model.parameters()).device
    n = hamiltonian.n

    assert n_samples % batch_size == 0, "n_samples must be divisible by batch_size"
    
    free_energy_arr = np.zeros(n_samples)

    for k in range(n_samples // batch_size):
        # Create beta_idx tensor for this batch
        beta_idx_tensor = torch.full((batch_size,), beta_idx, dtype=torch.long, device=device)

        # Sample from model
        samples = model.sample(batch_size, beta_idx_tensor)
        
        # Compute log probabilities
        log_prob = model.log_prob(samples, beta_idx_tensor)
        
        # Compute energy
        if patch_size > 1:
            spins = unpatch(samples, L, patch_size=patch_size) * 2.0 - 1.0
            energy = hamiltonian.energy(spins)
        else:
            spins = samples * 2.0 - 1.0
            energy = hamiltonian.energy(spins)

        # Free energy per spin
        # 评估时：(E + log_prob / beta) / n 正确计算每自旋自由能
        free_energy = (energy + log_prob / beta) / n
        free_energy_arr[k * batch_size : (k + 1) * batch_size] = free_energy.cpu().numpy()

    mean_free_energy = free_energy_arr.mean()
    std_free_energy = free_energy_arr.std() / np.sqrt(n_samples)
    
    return mean_free_energy, std_free_energy

@torch.no_grad()
def evaluate_all_temps(
    model: IsingFlashARModelPatchMultiTemp,
    hamiltonian: IsingHamiltonian,
    L: int,
    patch_size: int,
    betas: List[float],
    batch_size: int,
    n_samples: int,
    logger: Logger,
    out_filename: str,
) -> List[Tuple[float, float, float]]:
    """
    Evaluate all temperatures.

    Returns:
        List of (beta, mean_F, std_F) tuples
    """
    logger.log("\n" + "=" * 70)
    logger.log("Evaluating all temperatures...")
    logger.log("=" * 70)

    results = []
    for idx, beta in enumerate(betas):
        mean_F, std_F = evaluate_vfe(
            model=model,
            hamiltonian=hamiltonian,
            L=L,
            patch_size=patch_size,
            beta=beta,
            beta_idx=idx,
            batch_size=batch_size,
            n_samples=n_samples,
        )
        logger.log(f"beta={beta:.2f}\tF/n={mean_F:.6f}±{std_F:.6f}")
        results.append((beta, mean_F, std_F))
    # Save results
    eval_filename = f"{out_filename}_vfe_multitemp.txt"
    with open(eval_filename, "w") as f:
        f.write("# beta free_energy_per_spin free_energy_std\n")
        for beta, f_mean, f_std in results:
            f.write(f"{beta:.6f} {f_mean:.8f} {f_std:.8f}\n")
    logger.log("=" * 70 + "\n")
    return results

def main():
    args = parse_args()

    # Setup
    seed = setup_seed(args.seed)
    device = get_device(args.cuda)
    n = args.L * args.L  # Total number of spins

    # Setup beta values
    if args.betas is None:
        betas = DEFAULT_BETAS
    else:
        betas = sorted(args.betas)
    
    num_temps = len(betas)

    # Create output directory
    betas_str = "_".join([f"{b:.2f}" for b in betas])
    out_filename = f"{args.out_dir}/L{args.L}_{args.boundary}_multitemp_seed{seed}"
    ensure_dir(out_filename + ".log")

    logger = Logger(out_filename)
    checkpoint_manager = CheckpointManager(out_filename, args.save_step)

    # Initial setup logging
    if args.verbose:
        logger.log(f"Ising Model Multi-Temperature Free Energy Training")
        logger.log(f"=" * 70)
    logger.log(f"L={args.L}, N={n}, boundary={args.boundary}, seed={seed}")
    logger.log(f"Training {num_temps} temperatures: {betas}")
    logger.log(f"Samples per temperature: {args.samples_per_temp}")
    logger.log(f"Total batch size: {args.samples_per_temp * num_temps}")
    logger.log(f"Annealing strategy: THREE-PHASE CRITICAL over {args.annealing_steps} steps")
    logger.log(f"  Phase 1 (0-20%):  factor 0.00 -> 0.35 [fast warmup]")
    logger.log(f"  Phase 2 (20-70%): factor 0.35 -> 0.55 [critical wandering around β_c≈0.44]")
    logger.log(f"  Phase 3 (70-100%):factor 0.55 -> 1.00 [low-T hardening]")
    if args.verbose:
        logger.log(f"Device: {device}")
        logger.log("")

    # Create Hamiltonian
    hamiltonian = IsingHamiltonian(
        L=args.L,
        device=device,
        boundary=args.boundary,
    )
    logger.log(f"Hamiltonian: {hamiltonian}")
    logger.log("")

    # Create model
    model = IsingFlashARModelPatchMultiTemp(
        L=args.L,
        beta_bins=num_temps,
        M=2,
        patch_size=args.patch_size,
        token_dim=args.token_dim,
        pos_dim=args.pos_dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        device=str(device),
    ).to(device)

    logger.log(f"Using multi-temperature patched model with patch_size={args.patch_size}")
    n_params = count_parameters(model)
    logger.log(f"Model parameters: {n_params:,}")
    logger.log("")

    # Create optimizer
    optimizer = get_optimizer(args.optimizer, model, lr=args.lr)
    logger.log(f"Optimizer: {args.optimizer}, lr = {args.lr}")
    
    # Create scheduler
    scheduler = None
    if args.scheduler:
        warmup = LinearLR(optimizer, start_factor=1e-2, total_iters=args.warmup_steps)
        cosine_steps = args.num_steps - args.warmup_steps
        cosine = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=args.eta_min)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[args.warmup_steps]
        )
        logger.log(f"Scheduler: warmup({args.warmup_steps}) + cosine(eta_min={args.eta_min})")
    logger.log("")

    # Training loop
    logger.log("Starting training...")
    logger.log("-" * 70)
    start_time = time.time()

    for step in range(1, args.num_steps + 1):
        # Apply THREE-PHASE CRITICAL temperature annealing
        # annealing_factor: 0.0 -> 1.0 over annealing_steps
        if args.annealing_steps > 0:
            annealing_factor = get_focused_critical_annealing_factor(step, args.annealing_steps)
        else:
            annealing_factor = 1.0

        # Training step
        loss, stats = train_step_multitemp(
            model=model,
            hamiltonian=hamiltonian,
            optimizer=optimizer,
            betas=betas,
            samples_per_temp=args.samples_per_temp,
            L=args.L,
            patch_size=args.patch_size,
            annealing_factor=annealing_factor,
            clip_grad=args.clip_grad,
            scheduler=scheduler,
        )
        # Print progress
        if step % args.print_step == 0:
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']
            
            # Determine current annealing phase for logging
            if args.annealing_steps > 0:
                progress = step / args.annealing_steps
                if progress < 0.2:
                    phase_str = "P1:warmup"
                elif progress < 0.7:
                    phase_str = "P2:critical"
                elif progress < 1.0:
                    phase_str = "P3:harden"
                else:
                    phase_str = "done"
            else:
                phase_str = "off"

            log_msg = (
                f"Step {step}/{args.num_steps}: "          
                f"annealing = {annealing_factor:.4f} [{phase_str}], "
                f"lr = {current_lr:.2e}, "
                f"time = {elapsed:.1f}s"
            )
            logger.log(log_msg)

            # Log per-temperature stats in verbose mode
            if args.verbose:
                for beta in betas:
                    E_key = f"E_{beta:.2f}"
                    F_key = f"F_{beta:.2f}"
                    current_beta_key = f"current_beta_{beta:.2f}"
                    if E_key in stats and F_key in stats:
                        logger.log(
                            f"  β={beta:.2f} (current={stats[current_beta_key]:.4f}): "
                            f"E/n={stats[E_key]:.6f}, F/n={stats[F_key]:.6f}"
                        )

        # Evaluation
        if args.eval_interval > 0 and step % args.eval_interval == 0:
            logger.log(f"\nEvaluating at step {step}...")

            for idx, beta in enumerate(betas):
                mean_F, std_F = evaluate_vfe(
                    model=model,
                    hamiltonian=hamiltonian,
                    L=args.L,
                    patch_size=args.patch_size,
                    beta=beta,
                    beta_idx=idx,
                    batch_size=args.samples_per_temp * num_temps,
                    n_samples=args.eval_samples,
                )
                logger.log(f"[Eval@{step}] β={beta:.2f}, F/n={mean_F:.6f}±{std_F:.6f}")

        # Save checkpoint
        if args.save_step > 0 and step % args.save_step == 0:
            checkpoint_manager.save(step, model, optimizer, extra={'betas': betas})
            if args.verbose:
                logger.log(f"Checkpoint saved at step {step}\n")

            
    # Final evaluation
    logger.log("")
    logger.log("Training completed")
    logger.log("")
    
    results = evaluate_all_temps(
        model=model,
        hamiltonian=hamiltonian,
        L=args.L,
        patch_size=args.patch_size,
        betas=betas,
        batch_size=args.samples_per_temp * num_temps,
        n_samples=args.eval_samples,
        logger=logger,
        out_filename=out_filename,
    )
    
    
    # Save final model
    final_path = f"{out_filename}_final.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'betas': betas,
        'step': args.num_steps,
        'annealing_steps': args.annealing_steps,
    }, final_path)
    logger.log(f"Final model saved to {final_path}")
    
    # Save summary
    summary_path = f"{out_filename}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"2D Ising Model Multi-Temperature Free Energy Training Summary\n")
        f.write(f"=" * 70 + "\n")
        f.write(f"L = {args.L}\n")
        f.write(f"N = {n}\n")
        f.write(f"Boundary = {args.boundary}\n")
        f.write(f"Number of temperatures = {num_temps}\n")
        f.write(f"Temperatures (beta) = {betas}\n")
        f.write(f"Annealing strategy = THREE-PHASE CRITICAL\n")
        f.write(f"  Phase 1 (0-20%):   factor 0.00 -> 0.35 [fast warmup]\n")
        f.write(f"  Phase 2 (20-70%):  factor 0.35 -> 0.55 [critical wandering]\n")
        f.write(f"  Phase 3 (70-100%): factor 0.55 -> 1.00 [low-T hardening]\n")
        f.write(f"Annealing steps = {args.annealing_steps}\n")
        f.write(f"Warmup steps = {args.warmup_steps}\n")
        f.write(f"Seed = {seed}\n")
        f.write(f"Training steps = {args.num_steps}\n")
        f.write(f"Model parameters = {n_params}\n")
        f.write(f"\n")
        f.write(f"Final Free Energy Results:\n")
        f.write(f"{'-' * 70}\n")
        f.write(f"{'Beta':<10} {'F/n':<15} {'std(F/n)':<15}\n")
        f.write(f"{'-' * 70}\n")
        for beta, f_mean, f_std in results:
            f.write(f"{beta:<10.4f} {f_mean:<15.8f} {f_std:<15.8f}\n")
    
    logger.log(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()