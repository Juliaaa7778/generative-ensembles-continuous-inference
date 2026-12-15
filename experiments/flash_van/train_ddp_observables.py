#!/usr/bin/env python3
"""
Train FlashARModel on 2D Ising model using Distributed Data Parallel (DDP).
Supports multi-GPU training while maintaining free energy accuracy.

Key features:
- DDP for multi-GPU training (2 or 4 GPUs)
- Flash Attention and KV-cache compatible
- Multi-temperature training with three phase annealing annealing
- Proper gradient synchronization across GPUs
- Robust evaluation with all_reduce (no all_gather timeout)

Usage:
    # 2 GPUs
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train_ddp.py
    
    # 4 GPUs
    CUDA_VISIBLE_DEVICES=3,5,6,7 torchrun --nproc_per_node=4 train_ddp.py

Fixes over train_ddp_old.py:
- Replace all_gather with all_reduce of running statistics (avoids NCCL timeout)
- Set explicit NCCL timeout (3600s) via init_process_group
- Pass device_id to init_process_group (eliminates barrier warning)
- Add dist.barrier() between eval temperatures to keep ranks synchronized
- Add torch.cuda.empty_cache() during eval to manage GPU memory
- Adaptive eval batch size and sample count for large L
"""
import argparse
import time
import os
import math
import datetime
from typing import Optional, Tuple, List
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import warnings
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# Suppress harmless SequentialLR epoch-parameter deprecation warning.
# This warning is cosmetic and does NOT affect the actual LR values.
warnings.filterwarnings(
    "ignore",
    message=".*epoch parameter in scheduler.step.*",
    category=UserWarning,
)

from hamiltonian_ising import IsingHamiltonian
from model_ising import IsingFlashARModelPatchMultiTemp, unpatch
from muon import get_optimizer
from utils import (
    Logger,
    CheckpointManager,
    count_parameters,
    ensure_dir,
    setup_seed,
)


class LogProbWrapper(torch.nn.Module):
    """
    Wrapper that routes log_prob through DDP's forward() and optionally
    enforces Z2 symmetry: q_z2(s) = [q(s) + q(-s)] / 2.

    Why this wrapper is needed:
      DDP synchronizes gradients only for operations inside forward().
      The original code called model.module.log_prob() which bypasses DDP,
      so each GPU trained independently → higher variance, mode collapse.

    Z2 symmetry:
      The 2D Ising model has a global spin-flip symmetry: E(s) = E(-s).
      Without enforcing q(s) = q(-s), the model can collapse to one of the
      two degenerate ground states. Z2 enforcement via logsumexp guarantees
      both modes are equally weighted regardless of training dynamics.

    For patched tokens with patch_size p, each token encodes p² binary spins
    as an integer in [0, 2^(p²)-1]. The Z2 flip (all spins → -spins) maps
    token t → (2^(p²) - 1) - t  (bitwise NOT within p² bits).
    """
    def __init__(self, base_model, z2=False, patch_size=2):
        super().__init__()
        self.base_model = base_model
        self.z2 = z2
        if z2:
            self.max_token = 2 ** (patch_size ** 2) - 1

    def _z2_log_prob(self, samples, beta_indices):
        """Compute log q_z2(s) = logsumexp(log q(s), log q(-s)) - log(2)."""
        log_prob = self.base_model.log_prob(samples, beta_indices)
        samples_inv = self.max_token - samples  # Z2 flip all patches
        log_prob_inv = self.base_model.log_prob(samples_inv, beta_indices)
        log_prob_z2 = torch.logsumexp(
            torch.stack([log_prob, log_prob_inv]), dim=0) - math.log(2)
        return log_prob_z2

    def forward(self, samples, beta_indices):
        """Forward pass = log_prob (goes through DDP for gradient sync)."""
        if self.z2:
            return self._z2_log_prob(samples, beta_indices)
        return self.base_model.log_prob(samples, beta_indices)

    def sample(self, batch_size, beta_indices):
        """Sample with optional Z2 random flip."""
        samples = self.base_model.sample(batch_size, beta_indices)
        if self.z2:
            # Randomly flip all spins in each sample with 50% probability
            flip = torch.randint(
                2, (batch_size, 1), device=samples.device, dtype=samples.dtype)
            samples = samples * (1 - flip) + (self.max_token - samples) * flip
        return samples

    def log_prob(self, samples, beta_indices):
        """For evaluation (no DDP needed)."""
        if self.z2:
            return self._z2_log_prob(samples, beta_indices)
        return self.base_model.log_prob(samples, beta_indices)

# Default beta values (can be overridden by command line arguments)
DEFAULT_BETAS = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.43, 0.435, 0.445, 0.45, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00]

# NCCL timeout: 1 hour (sufficient for large L evaluation)
NCCL_TIMEOUT_SECONDS = 3600


def setup_distributed():
    """Initialize distributed training environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        print('Not using distributed mode')
        return -1, 1, -1
    
    torch.cuda.set_device(local_rank)
    
    # FIX: pass device_id to avoid "devices currently unknown" barrier warning
    # FIX: set explicit timeout to avoid NCCL watchdog timeout during eval
    dist.init_process_group(
        backend='nccl',
        timeout=datetime.timedelta(seconds=NCCL_TIMEOUT_SECONDS),
        device_id=torch.device(f'cuda:{local_rank}'),
    )
    
    # Synchronize all processes
    dist.barrier()
    
    return rank, world_size, local_rank

def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()

def get_focused_critical_annealing_factor(step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    progress = min(step / total_steps, 1.0)  # clamp防止step>total_steps时factor>1
    if progress < 0.2:
        return 0.35 * (progress / 0.2)
    elif progress < 0.7:
        return 0.35 + 0.20 * ((progress - 0.2) / 0.5)
    else:
        return 0.55 + 0.45 * ((progress - 0.7) / 0.3)
    
def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train FlashARModel on Ising model with DDP"
    )

    # System parameters
    parser.add_argument("--L", type=int, default=64, help="Number of spins")
    parser.add_argument("--boundary", type=str, default="OBC", choices=["OBC", "PBC"],
                        help="Boundary condition (OBC: open, PBC: periodic)")
    parser.add_argument("--betas", type=float, nargs='+', default=None, help="List of inverse temperatures to train (default: 0.1 to 1.0)")
    parser.add_argument("--annealing_steps", type=int, default=10000, 
                        help="Number of steps to complete three phase critical annealing (0 to disable, recommended: 5000-8000 for 2M params)")
    parser.add_argument("--seed", type=int, default=7, help="Random seed (0 for random)")

    # Model parameters
    parser.add_argument("--patch_size", type=int, default=2, help="Patch size (1 for no patching, >1 for patched model)")
    parser.add_argument("--token_dim", type=int, default=64, help="Token embedding dimension")
    parser.add_argument("--pos_dim", type=int, default=256, help="Positional embedding dimension")
    parser.add_argument("--n_layers", type=int, default=2, help="Number of transformer layers")
    parser.add_argument("--n_heads", type=int, default=4, help="Number of attention heads")

    # Training parameters
    parser.add_argument("--total_batch_size", type=int, default=2000, 
                        help="Total batch size across all temperatures (divided equally among temps)")
    parser.add_argument("--num_steps", type=int, default=10000, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--optimizer", type=str, default="muon", choices=["adam", "adamw", "muon"])
    parser.add_argument("--clip_grad", type=float, default=1.0, help="Gradient clipping (0 to disable)")
    parser.add_argument("--z2", action="store_true", 
                        help="Enforce Z2 symmetry: q(s--z2)=q(-s) to prevent mode collapse at low T")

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
    parser.add_argument("--eval_batch_size", type=int, default=0,
                        help="Batch size for evaluation (0 = auto based on L)")
    
    # Output parameters
    parser.add_argument("--print_step", type=int, default=100, help="Print interval")
    parser.add_argument("--save_step", type=int, default=5000, help="Checkpoint save interval")
    parser.add_argument("--out_dir", type=str, default="out/L64_49temps_observables", help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    # Device
    parser.add_argument("--cuda", type=int, default=0, help="CUDA device ID (-1 for CPU)")

    return parser.parse_args()


def get_eval_params(L: int, eval_samples: int, eval_batch_size: int) -> Tuple[int, int]:
    """
    Determine appropriate eval_samples and eval_batch_size for given L.
    For large L, autoregressive sampling is very expensive, so we reduce defaults.
    """
    if eval_batch_size > 0:
        batch_size = eval_batch_size
    else:
        # Auto batch size: smaller for larger L to avoid OOM
        if L <= 32:
            batch_size = 200
        elif L <= 64:
            batch_size = 100
        elif L <= 128:
            batch_size = 25
        else:
            batch_size = 10
    
    return eval_samples, batch_size


def train_step_multitemp_ddp(
    model: DDP,
    hamiltonian: IsingHamiltonian,
    optimizer: torch.optim.Optimizer,
    betas: List[float],
    samples_per_temp: int,
    L: int,
    patch_size: int,
    rank: int,
    world_size: int,
    annealing_factor: float = 1.0,
    clip_grad: float = 0.0,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> Tuple[float, dict]:
    
    """
    DDP training step for multiple temperatures.
    
    Key differences from single-GPU version:
    - Each GPU generates samples_per_temp // world_size samples per temperature
    - Gradients are automatically synchronized by DDP
    - Statistics are gathered across all GPUs for logging
    """
    model.train()
    device = torch.device(f'cuda:{rank}')
    n = hamiltonian.n
    num_temps = len(betas)

    # Each GPU handles a portion of samples
    local_samples_per_temp = samples_per_temp // world_size

    total_batch_size = local_samples_per_temp * num_temps

    # Create beta indices: [0,0,...,0, 1,1,...,1, ..., num_temps-1,...]
    beta_indices = torch.arange(num_temps, device=device).repeat_interleave(local_samples_per_temp)

    # Apply Three Phase Critical annealing
    betas_tensor = torch.tensor(betas, dtype=torch.float32, device=device)
    current_betas = betas_tensor[beta_indices] * annealing_factor

    # Sample from the model (no gradients needed, bypass DDP is safe)
    # Z2 random flip is handled inside LogProbWrapper.sample()
    with torch.no_grad():
        samples = model.module.sample(total_batch_size, beta_indices)

    # Compute log probabilities THROUGH DDP (critical for gradient sync!)
    # With Z2: forward() computes logsumexp(log q(s), log q(-s)) - log(2)
    # Without Z2: forward() computes log q(s)
    log_prob = model(samples, beta_indices)

    # Compute energy (no gradients needed)
    with torch.no_grad():
        if patch_size > 1:
            spins = unpatch(samples, L, patch_size=patch_size) * 2.0 - 1.0
            energy = hamiltonian.energy(spins)
        else:
            spins = samples * 2.0 - 1.0
            energy = hamiltonian.energy(spins)

        # Variational free energy per sample: beta * E + log(q)
        per_sample_loss = current_betas * energy + log_prob

        # Synchronize REINFORCE baseline across all GPUs
        reshaped_loss = per_sample_loss.view(num_temps, local_samples_per_temp)
        local_sum = reshaped_loss.sum(dim=1, keepdim=True)  # [num_temps, 1]
        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        baseline = local_sum / (local_samples_per_temp * world_size)  # global mean

        # Advantages with globally-synchronized per-temperature baseline
        advantages = per_sample_loss - baseline.repeat_interleave(local_samples_per_temp)

    # REINFORCE loss: sum over all temperatures
    loss_per_temp = (log_prob * advantages).view(num_temps, local_samples_per_temp).mean(dim=1)
    loss_reinforce = loss_per_temp.sum()

    # Backward pass (DDP automatically synchronizes gradients)
    optimizer.zero_grad()
    loss_reinforce.backward()

    if clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    # =========================================================================
    # FIX: Use all_reduce instead of all_gather for statistics
    # Only communicate 2 scalars per temperature (sum_energy, sum_loss) + count
    # instead of gathering all individual sample values
    # =========================================================================
    with torch.no_grad():
        stats = {}

        # Compute local per-temperature statistics
        local_stats = torch.zeros(num_temps, 3, device=device)  # [sum_E, sum_loss, count]
        for i in range(num_temps):
            mask = beta_indices == i
            local_stats[i, 0] = energy[mask].sum()
            local_stats[i, 1] = per_sample_loss[mask].sum()
            local_stats[i, 2] = mask.sum().float()

        # All-reduce: sum across all GPUs (tiny communication: num_temps * 3 floats)
        dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)

        if rank == 0:
            for i, beta in enumerate(betas):
                count = local_stats[i, 2].item()
                if count > 0:
                    temp_energy = local_stats[i, 0].item() / (count * n)
                    temp_loss = local_stats[i, 1].item() / count

                    if annealing_factor > 0:
                        temp_free_energy = temp_loss / (beta * annealing_factor) / n
                    else:
                        temp_free_energy = float('nan')

                    stats[f"E_{beta:.2f}"] = temp_energy
                    stats[f"F_{beta:.2f}"] = temp_free_energy
                    stats[f"current_beta_{beta:.2f}"] = (beta * annealing_factor)

    return loss_reinforce.item(), stats


def evaluate_vfe(
    model: DDP,
    hamiltonian: IsingHamiltonian,
    L: int,
    patch_size: int,
    beta: float,
    beta_idx: int,
    batch_size: int,
    n_samples: int,
    rank: int,
    world_size: int,
) -> Tuple[float, float]:
    """
    Evaluate variational free energy with DDP.
    
    FIX: Use Welford's online algorithm for running mean/variance on each rank,
    then all_reduce to combine. This avoids gathering huge tensors and prevents
    NCCL timeouts for large L.
    """
    model.eval()
    device = torch.device(f'cuda:{rank}')
    n = hamiltonian.n

    # Each GPU handles a portion
    local_n_samples = n_samples // world_size
    n_batches = (local_n_samples + batch_size - 1) // batch_size

    # Running statistics: [count, sum, sum_of_squares]
    local_count = 0
    local_sum = torch.tensor(0.0, dtype=torch.float64, device=device)
    local_sum_sq = torch.tensor(0.0, dtype=torch.float64, device=device)

    samples_done = 0

    with torch.no_grad():
        for batch_idx in range(n_batches):
            current_batch = min(batch_size, local_n_samples - samples_done)
            if current_batch <= 0:
                break

            beta_indices = torch.full((current_batch,), beta_idx, dtype=torch.long, device=device)

            samples = model.module.sample(current_batch, beta_indices)
            
            # Chunked log_prob to avoid OOM
            chunk_size = min(50, current_batch)
            log_probs = []
            for i in range(0, current_batch, chunk_size):
                end_idx = min(i + chunk_size, current_batch)
                chunk_samples = samples[i:end_idx]
                chunk_beta_indices = beta_indices[i:end_idx]
                chunk_log_prob = model.module.log_prob(chunk_samples, chunk_beta_indices)
                log_probs.append(chunk_log_prob)
                
            log_prob = torch.cat(log_probs)
            
            # Compute energy
            if patch_size > 1:
                spins = unpatch(samples, L, patch_size=patch_size) * 2.0 - 1.0
                energy = hamiltonian.energy(spins)
            else:
                spins = samples * 2.0 - 1.0
                energy = hamiltonian.energy(spins)

            vfe = (beta * energy + log_prob) / (beta * n)  # free energy per spin

            # Accumulate running statistics (in float64 for numerical stability)
            local_count += current_batch
            local_sum += vfe.to(torch.float64).sum()
            local_sum_sq += (vfe.to(torch.float64) ** 2).sum()

            samples_done += current_batch

            # Periodically free memory for large L
            if L >= 64 and batch_idx % 20 == 0:
                del samples, log_prob, spins, energy, vfe, log_probs
                torch.cuda.empty_cache()

    # =========================================================================
    # FIX: all_reduce of 3 scalars instead of all_gather of all free energies
    # This is O(1) communication regardless of n_samples
    # =========================================================================
    stats = torch.tensor([float(local_count), local_sum.item(), local_sum_sq.item()],
                         dtype=torch.float64, device=device)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    total_count = stats[0].item()
    total_sum = stats[1].item()
    total_sum_sq = stats[2].item()

    if total_count > 0:
        mean_F = total_sum / total_count
        variance = (total_sum_sq / total_count) - (mean_F ** 2)
        std_F = max(variance, 0.0) ** 0.5
    else:
        mean_F = 0.0
        std_F = 0.0

    return mean_F, std_F


def evaluate_observables(
    model: DDP,
    hamiltonian: IsingHamiltonian,
    L: int,
    patch_size: int,
    beta: float,
    beta_idx: int,
    batch_size: int,
    n_samples: int,
    rank: int,
    world_size: int,
) -> dict:
    """
    在单个训练温度点 beta 上直接 MC 采样，统计：
      - 能量 per site:       E/N
      - 磁化强度:            |<s>|  (per sample then averaged)
      - 比热容 per site:     C_v = beta^2 * Var(E) / N

    采样分布 = 模型分布 q(s; beta)，与 evaluate_vfe 使用完全相同的采样逻辑。
    DDP 策略：各 rank 独立采样，累积局部统计量，all_reduce 后在 rank 0 计算结果。
    """
    model.eval()
    device = torch.device(f'cuda:{rank}')
    n = hamiltonian.n  # N = L*L

    local_n_samples = n_samples // world_size
    n_batches = (local_n_samples + batch_size - 1) // batch_size

    # 局部统计量: [count, sum_E, sum_E2, sum_M]  (float64 保证精度)
    local_stats = torch.zeros(4, dtype=torch.float64, device=device)

    samples_done = 0

    with torch.no_grad():
        for batch_idx in range(n_batches):
            current_batch = min(batch_size, local_n_samples - samples_done)
            if current_batch <= 0:
                break

            beta_indices = torch.full((current_batch,), beta_idx, dtype=torch.long, device=device)
            samples = model.module.sample(current_batch, beta_indices)

            # 转换为自旋 ±1
            if patch_size > 1:
                spins = unpatch(samples, L, patch_size=patch_size) * 2.0 - 1.0
            else:
                spins = samples * 2.0 - 1.0

            # 能量 shape: [batch]
            energy = hamiltonian.energy(spins)

            # 磁化强度: 每个样本的 |平均自旋|，shape: [batch]
            mag = torch.abs(spins.view(current_batch, -1).mean(dim=1))

            local_stats[0] += current_batch
            local_stats[1] += energy.to(torch.float64).sum()
            local_stats[2] += (energy.to(torch.float64) ** 2).sum()
            local_stats[3] += mag.to(torch.float64).sum()

            samples_done += current_batch

            # 定期释放显存
            if L >= 64 and batch_idx % 20 == 0:
                del samples, spins, energy, mag
                torch.cuda.empty_cache()

    # 跨 GPU 汇总
    dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)

    total_count = local_stats[0].item()
    e_mean  = local_stats[1].item() / total_count          # <E>
    e2_mean = local_stats[2].item() / total_count          # <E²>
    m_mean  = local_stats[3].item() / total_count          # <|M|>

    e_var = e2_mean - e_mean ** 2                          # Var(E)
    specific_heat = (beta ** 2) * e_var / n                # C_v / N

    return {
        'beta':          beta,
        'energy':        e_mean / n,                       # E per site
        'magnetization': m_mean,                           # |<s>|
        'specific_heat': specific_heat,                    # C_v per site
    }


def evaluate_all_temps(
    model: DDP,
    hamiltonian: IsingHamiltonian,
    L: int,
    patch_size: int,
    betas: List[float],
    batch_size: int,
    n_samples: int,
    rank: int,
    world_size: int,
    logger: Logger,
    out_filename: str,
) -> List[Tuple[float, float, float]]:
    """Evaluate all temperatures: VFE + observables (E, M, Cv)."""
    vfe_results = []
    obs_results = []

    if rank == 0:
        logger.log("Final Evaluation:")
        logger.log("-" * 70)

    for idx, beta in enumerate(betas):
        # barrier between temperatures to keep ranks synchronized
        dist.barrier()

        # ---- 原有的 VFE 评估（不变） ----
        mean_F, std_F = evaluate_vfe(
            model=model,
            hamiltonian=hamiltonian,
            L=L,
            patch_size=patch_size,
            beta=beta,
            beta_idx=idx,
            batch_size=batch_size,
            n_samples=n_samples,
            rank=rank,
            world_size=world_size,
        )

        # ---- 新增的物理量评估 ----
        res = evaluate_observables(
            model=model,
            hamiltonian=hamiltonian,
            L=L,
            patch_size=patch_size,
            beta=beta,
            beta_idx=idx,
            batch_size=batch_size,
            n_samples=n_samples,
            rank=rank,
            world_size=world_size,
        )

        if rank == 0:
            vfe_results.append((beta, mean_F, std_F))
            obs_results.append(res)
            logger.log(
                f"β={beta:.4f}: F/n={mean_F:.8f}±{std_F:.8f} | "
                f"E={res['energy']:.6f} | M={res['magnetization']:.6f} | "
                f"Cv={res['specific_heat']:.6f}"
            )

    if rank == 0:
        # ---- 原有的 VFE 文件（不变） ----
        vfe_path = f"{out_filename}_vfe_multitemp.txt"
        with open(vfe_path, "w") as f:
            f.write("# beta free_energy_per_spin free_energy_std\n")
            for beta, f_mean, f_std in vfe_results:
                f.write(f"{beta:.6f} {f_mean:.8f} {f_std:.8f}\n")

        # ---- 新增的三个物理量文件 ----
        energy_path = f"{out_filename}_energy.txt"
        with open(energy_path, "w") as f:
            f.write("# beta energy_per_site\n")
            for r in obs_results:
                f.write(f"{r['beta']:.6f} {r['energy']:.8f}\n")

        mag_path = f"{out_filename}_magnetization.txt"
        with open(mag_path, "w") as f:
            f.write("# beta abs_magnetization\n")
            for r in obs_results:
                f.write(f"{r['beta']:.6f} {r['magnetization']:.8f}\n")

        cv_path = f"{out_filename}_specificheat.txt"
        with open(cv_path, "w") as f:
            f.write("# beta specific_heat_per_site\n")
            for r in obs_results:
                f.write(f"{r['beta']:.6f} {r['specific_heat']:.8f}\n")

        logger.log("-" * 70)
        logger.log(f"Saved: {vfe_path}")
        logger.log(f"Saved: {energy_path}")
        logger.log(f"Saved: {mag_path}")
        logger.log(f"Saved: {cv_path}")
        logger.log("=" * 70 + "\n")

    return vfe_results   # 保持原返回类型，main() 无需改动


def main():
    args = parse_args()

    # Setup distributed environment
    rank, world_size, local_rank = setup_distributed()
    
    # Set device
    if rank >= 0:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        rank = 0
        world_size = 1

    # Setup seed
    seed = args.seed if args.seed > 0 else int(time.time())

    # 先用统一种子初始化模型（保证所有rank权重一致）
    setup_seed(seed)


    # System parameters
    n = args.L * args.L
    if args.betas is None:
        betas = DEFAULT_BETAS
    else:
        betas = sorted(args.betas)
    num_temps = len(betas)

    # Compute samples_per_temp from total_batch_size
    samples_per_temp = args.total_batch_size // num_temps
    if samples_per_temp * num_temps != args.total_batch_size:
        adjusted = samples_per_temp * num_temps
        if rank == 0:
            print(f"Warning: total_batch_size {args.total_batch_size} not divisible by {num_temps} temps, "
                  f"using {adjusted} (samples_per_temp={samples_per_temp})")
    
    if samples_per_temp % world_size != 0:
        samples_per_temp = (samples_per_temp // world_size) * world_size
        if rank == 0:
            print(f"Warning: adjusted samples_per_temp to {samples_per_temp} for divisibility by {world_size} GPUs")

    # Determine eval parameters based on L
    eval_samples, eval_batch_size = get_eval_params(args.L, args.eval_samples, args.eval_batch_size)

    # Logger and checkpoint manager (only on rank 0)
    if rank == 0:
        out_filename = f"{args.out_dir}/L{args.L}_{args.boundary}_ddp_seed{seed}"
        ensure_dir(out_filename + ".log")
        logger = Logger(out_filename)
        checkpoint_manager = CheckpointManager(out_filename, args.save_step)
        
        logger.log(f"Ising Model DDP Training")
        logger.log(f"=" * 70)
        logger.log(f"World size: {world_size} GPUs")
        logger.log(f"L={args.L}, N={n}, boundary={args.boundary}, seed={seed}")
        logger.log(f"Training {num_temps} temperatures: {betas}")
        logger.log(f"Samples per temperature: {samples_per_temp} (per GPU: {samples_per_temp // world_size})")
        logger.log(f"Total batch size: {samples_per_temp * num_temps}")
        logger.log(f"Annealing: THREE-PHASE CRITICAL over {args.annealing_steps} steps")
        logger.log(f"  Phase 1 (0-20%):  factor 0.00 -> 0.35 [fast warmup]")
        logger.log(f"  Phase 2 (20-70%): factor 0.35 -> 0.55 [critical wandering]")
        logger.log(f"  Phase 3 (70-100%):factor 0.55 -> 1.00 [low-T hardening]")
        logger.log(f"Eval: {eval_samples} samples, batch_size={eval_batch_size}")
        logger.log(f"Z2 symmetry: {'ENABLED' if args.z2 else 'disabled'}")
        logger.log(f"NCCL timeout: {NCCL_TIMEOUT_SECONDS}s")
        logger.log("")
    else:
        logger = None
        checkpoint_manager = None
        out_filename = "" 

    # Create Hamiltonian
    hamiltonian = IsingHamiltonian(L=args.L, device=device, boundary=args.boundary)

    if rank == 0:
        logger.log(f"Hamiltonian: {hamiltonian}")
        logger.log("")

    # Create model
    base_model = IsingFlashARModelPatchMultiTemp(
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

    # Wrap: LogProbWrapper handles Z2 + routes log_prob through forward()
    # Then DDP wraps the whole thing for gradient synchronization
    wrapped_model = LogProbWrapper(base_model, z2=args.z2, patch_size=args.patch_size)
    model = DDP(wrapped_model, device_ids=[local_rank], output_device=local_rank)
    torch.manual_seed(seed + rank)
    if rank == 0: 
        n_params = count_parameters(model)
        logger.log(f"Model parameters: {n_params:,}")
        logger.log(f"Using DDP with {world_size} GPUs")
        logger.log("")

    # Create optimizer
    optimizer = get_optimizer(args.optimizer, model, lr=args.lr)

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
        if rank == 0:
            logger.log(f"Scheduler: warmup({args.warmup_steps}) + cosine(eta_min={args.eta_min})")
            logger.log("")

    # Training loop
    if rank == 0:
        logger.log("Starting training...")
        logger.log("-" * 70)
        start_time = time.time()

    for step in range(1, args.num_steps + 1):
        # Apply Three-Phase-Critical temperature annealing
        if args.annealing_steps > 0:
            annealing_factor = get_focused_critical_annealing_factor(step, args.annealing_steps)
        else:
            annealing_factor = 1.0

        # Training step
        loss, stats = train_step_multitemp_ddp(
            model=model,
            hamiltonian=hamiltonian,
            optimizer=optimizer,
            betas=betas,
            samples_per_temp=samples_per_temp,
            L=args.L,
            patch_size=args.patch_size,
            rank=rank,
            world_size=world_size,
            annealing_factor=annealing_factor,
            clip_grad=args.clip_grad,
            scheduler=scheduler,
        )
        # Print progress (only rank 0)
        if rank == 0 and step % args.print_step == 0:
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']
            
            log_msg = (
                f"Step {step}/{args.num_steps}: "          
                f"annealing = {annealing_factor:.4f}, "
                f"lr = {current_lr:.2e}, "
                f"time = {elapsed:.1f}s"
            )
            logger.log(log_msg)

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
            if rank == 0:
                logger.log(f"\nEvaluating at step {step}...")

            # FIX: barrier before eval to ensure all ranks enter eval together
            dist.barrier()

            for idx, beta in enumerate(betas):
                mean_F, std_F = evaluate_vfe(
                    model=model,
                    hamiltonian=hamiltonian,
                    L=args.L,
                    patch_size=args.patch_size,
                    beta=beta,
                    beta_idx=idx,
                    batch_size=eval_batch_size,
                    n_samples=eval_samples,
                    rank=rank,
                    world_size=world_size,
                )
                if rank == 0:
                    logger.log(f"[Eval@{step}] β={beta:.2f}, F/n={mean_F:.6f}±{std_F:.6f}")

            # FIX: barrier after eval to ensure all ranks finish before resuming training
            dist.barrier()

            # Free eval memory before resuming training
            torch.cuda.empty_cache()

        # Save checkpoint
        if rank == 0 and args.save_step > 0 and step % args.save_step == 0:
            checkpoint_manager.save(step, model.module.base_model, optimizer, extra={'betas': betas})
            if args.verbose:
                logger.log(f"Checkpoint saved at step {step}\n")
            
    # Final evaluation
    if rank == 0:
        logger.log("")
        logger.log("Training completed")
        logger.log("")
    
    dist.barrier()

    results = evaluate_all_temps(
        model=model,
        hamiltonian=hamiltonian,
        L=args.L,
        patch_size=args.patch_size,
        betas=betas,
        batch_size=eval_batch_size,
        n_samples=eval_samples,
        rank=rank,
        world_size=world_size,
        logger=logger if rank == 0 else None,
        out_filename=out_filename if rank == 0 else "",
    )
    
    if rank == 0:
        # Save final model
        final_path = f"{out_filename}_final.pt"
        torch.save({
            'model_state_dict': model.module.base_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'betas': betas,
            'step': args.num_steps,
            'annealing_steps': args.annealing_steps,
            # 新增: 保存模型架构参数，供 build_sample_pool_ddp.py 使用
            'model_config': {
                'L': args.L,
                'patch_size': args.patch_size,
                'token_dim': args.token_dim,
                'pos_dim': args.pos_dim,
                'n_layers': args.n_layers,
                'n_heads': args.n_heads,
            },
            'boundary': args.boundary,
        }, final_path)
        logger.log(f"Final model saved to {final_path}")
        
        # Save summary
        summary_path = f"{out_filename}_summary.txt"
        with open(summary_path, "w") as f:
            f.write(f"2D Ising Model DDP Training Summary\n")
            f.write(f"=" * 70 + "\n")
            f.write(f"World size = {world_size} GPUs\n")
            f.write(f"L = {args.L}\n")
            f.write(f"N = {n}\n")
            f.write(f"Boundary = {args.boundary}\n")
            f.write(f"Number of temperatures = {num_temps}\n")
            f.write(f"Temperatures (beta) = {betas}\n")
            f.write(f"Annealing steps = {args.annealing_steps}\n")
            f.write(f"Z2 symmetry = {args.z2}\n")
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
    # Cleanup
    cleanup_distributed()

if __name__ == "__main__":
    main()