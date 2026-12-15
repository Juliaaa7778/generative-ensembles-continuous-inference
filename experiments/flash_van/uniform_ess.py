"""
ESS estimation using a UNIFORM mixture (alpha_k = 1/K) over a sample pool.
This is the ablation baseline that drops the MH chain used in ess.py.

Outputs only uniform_ess_results.txt and uniform_ess_results_training.txt.
"""

import os
import argparse
import numpy as np
from scipy.special import logsumexp

from build_sample_pool_ddp import SamplePoolBuilder

# ============================================================
#  Core Computation
# ============================================================

def compute_ess_for_beta(pool, target_beta):
    """
    ESS at target_beta with uniform mixture weights alpha_k = 1/K.
    No MCMC, no reweighting — the full pool is used directly.
    """
    energies         = pool['energies']
    log_probs_matrix = pool['log_probs_matrix']
    K = log_probs_matrix.shape[1]

    # log alpha_k = -log K (uniform)
    log_weight_k = -np.log(K)

    # log q_mix(x) = LogSumExp_k ( log(1/K) + log q_{beta_k}(x) )
    log_q_mix = logsumexp(log_probs_matrix + log_weight_k, axis=1)

    # log w(x) = log p*(x) - log q_mix(x), with log p*(x) = -beta * E(x)
    log_w = -target_beta * energies - log_q_mix

    # Self-normalized weights
    log_w_tilde = log_w - logsumexp(log_w)

    # ESS = 1 / sum(w_tilde^2) = exp(-LogSumExp(2 * log_w_tilde))
    ess = np.exp(-logsumexp(2.0 * log_w_tilde))

    return ess

# ============================================================
#  Main
# ============================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool_path",        type=str, default=None)
    p.add_argument("--model_path",       type=str, default=None)
    p.add_argument("--device",           type=str, default="cuda:5")
    p.add_argument("--samples_per_beta", type=int, default=2000)
    p.add_argument("--batch_size",       type=int, default=1000)
    p.add_argument("--boundary",         type=str, default="OBC", choices=["OBC", "PBC"])
    p.add_argument("--z2",               action="store_true")
    p.add_argument("--out_dir",          type=str, default=None)

    g = p.add_argument_group("Architecture (only needed for old checkpoints)")
    g.add_argument("--L",          type=int, default=64)
    g.add_argument("--patch_size", type=int, default=2)
    g.add_argument("--token_dim",  type=int, default=64)
    g.add_argument("--pos_dim",    type=int, default=256)
    g.add_argument("--n_layers",   type=int, default=2)
    g.add_argument("--n_heads",    type=int, default=4)

    args = p.parse_args()

    # ---- Load Data ----
    if args.pool_path is not None:
        pool    = SamplePoolBuilder.load_sample_pool(args.pool_path)
        out_dir = args.out_dir or os.path.dirname(args.pool_path) or "."
    elif args.model_path is not None:
        builder = SamplePoolBuilder(
            model_path=args.model_path, device=args.device,
            boundary=args.boundary, z2=args.z2,
            L=args.L, patch_size=args.patch_size,
            token_dim=args.token_dim, pos_dim=args.pos_dim,
            n_layers=args.n_layers, n_heads=args.n_heads,
        )
        pool = builder.build_sample_pool(
            samples_per_beta=args.samples_per_beta,
            batch_size=args.batch_size,
        )
        pool_path = os.path.join(os.path.dirname(args.model_path) or ".", "sample_pool.npz")
        builder.save_sample_pool(pool, pool_path)
        out_dir = args.out_dir or os.path.dirname(args.model_path) or "."
    else:
        p.error("Must specify either --pool_path or --model_path")

    os.makedirs(out_dir, exist_ok=True)

    # ---- Setup Betas ----
    training_betas = pool['betas']
    total_samples  = len(pool['energies'])

    b_min, b_max = training_betas.min(), training_betas.max()
    target_betas = np.linspace(b_min, b_max, 200)

    print(f"Training betas : {len(training_betas)} points  [{b_min:.4f}, {b_max:.4f}]")
    print(f"Target betas   : {len(target_betas)} points")
    print(f"Total samples  : {total_samples}")
    print(f"Mixture weights: uniform (alpha_k = 1/K)")

    # ---- Compute Metrics ----
    print("Computing ESS metrics (uniform mixture)...")

    ess_target = [compute_ess_for_beta(pool, b) for b in target_betas]
    ess_train  = [compute_ess_for_beta(pool, b) for b in training_betas]

    # Calculate fractions (normalized)
    ess_frac_target = np.array(ess_target) / total_samples
    ess_frac_train  = np.array(ess_train) / total_samples

    # ---- Save Numerical Results ----
    txt_path = os.path.join(out_dir, "uniform_ess_results.txt")
    with open(txt_path, "w") as f:
        f.write(f"{'beta':<12}  {'ESS':<15}  {'Norm_ESS':<15}\n")
        f.write("-" * 46 + "\n")
        for b, e, ess_f in zip(target_betas, ess_target, ess_frac_target):
            f.write(f"{b:<12.6f}  {e:<15.4f}  {ess_f:<15.4f}\n")
    print(f"Numerical results saved to {txt_path}")

    # ---- Save Training Beta Results ----
    train_txt_path = os.path.join(out_dir, "uniform_ess_results_training.txt")
    with open(train_txt_path, "w") as f:
        f.write(f"{'beta':<12}  {'ESS':<15}  {'Norm_ESS':<15}\n")
        f.write("-" * 46 + "\n")
        for b, e, ess_f in zip(training_betas, ess_train, ess_frac_train):
            f.write(f"{b:<12.6f}  {e:<15.4f}  {ess_f:<15.4f}\n")
    print(f"Training beta results saved to {train_txt_path}")

if __name__ == "__main__":
    main()
