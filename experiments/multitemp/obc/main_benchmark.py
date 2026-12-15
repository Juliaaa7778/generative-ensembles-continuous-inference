import os

import numpy as np
import torch
import yaml
from tqdm import tqdm

from args import args
from model_benchmark import Transformer, TransformerConfig, beta_to_idx, BETAS
from utils import ising_energy, patch_to_config

def get_lr_scheduler(epoch, total_epochs, lr_init, lr_final_ratio):
    """
    Linear learning rate scheduler that decreases from lr_init to lr_final_ratio * lr_init
    """
    lr_ratio = 1.0 - (1.0 - lr_final_ratio) * (epoch / total_epochs)
    return lr_init * lr_ratio

@torch.no_grad()
def evaluate_vfe(args, model, beta, n_samples=102400):
    n_samples = (n_samples // args.batch_size) * args.batch_size
    beta_idx = beta_to_idx(beta)
    free_energy_arr = np.zeros((n_samples,))
    for k in range(n_samples // args.batch_size):
        x = model.sample(args.batch_size, beta_idx)
        cfgs = patch_to_config(x, args.L, args.px, args.py)
        energy = ising_energy(2.0 * cfgs - 1, pbdc=False)

        beta_idx_tensor = torch.full((args.batch_size,), beta_idx, dtype=torch.long, device=args.device)
        log_probs = model(x, beta_idx_tensor)

        loss = log_probs / beta + energy
        free_energy_ = loss.mean().item() / args.L**2
        free_energy_arr[k * args.batch_size : (k + 1) * args.batch_size] = free_energy_
    free_energy_mean = free_energy_arr.mean()
    free_energy_std = free_energy_arr.std() / np.sqrt(n_samples)

    return free_energy_mean, free_energy_std

@torch.no_grad()
def evaluate_all_temps(args, model, betas):
    print("\n" + "=" * 60)
    print("Evaluating all temperatures...")
    print("=" * 60)

    results = []
    for beta in betas:
        free_energy_mean, free_energy_std = evaluate_vfe(args, model, beta)
        print(f"beta={beta:.2f}\tf={free_energy_mean:.6g}\tf_std={free_energy_std:.6g}")
        results.append((beta, free_energy_mean, free_energy_std))

    # Save results
    with open(os.path.join(args.path, "vfe_multitemp.txt"), "w", newline="\n") as f:
        f.write("# beta free_energy free_energy_std\n")
        for beta, f_mean, f_std in results:
            f.write(f"{beta:.2f} {f_mean} {f_std}\n")
    print("=" * 60 + "\n")
    return results


def train_multitemp_all(args, model, optimizer, start_epoch, betas):
    torch.set_float32_matmul_precision('high')
    # Match model dtype for consistency
    model_dtype = next(model.parameters()).dtype
    betas_all = torch.tensor(betas, dtype=model_dtype, device=args.device)
    num_temps = len(betas_all)

    samples_per_temp = 100
    total_batch_size = samples_per_temp * num_temps
    print(f"\nTraining {num_temps} temperatures in parallel.")


    pbar = tqdm(range(start_epoch, start_epoch + args.epochs), desc="Training")

    for epoch in pbar:
        beta_indices = torch.arange(num_temps, device=args.device).repeat_interleave(samples_per_temp)

        annealing_factor = 1 - args.annealing**epoch if args.annealing > 0 else 1.0
        current_betas = betas_all[beta_indices] * annealing_factor

        if args.use_lr_scheduler:
            lr = get_lr_scheduler(epoch - start_epoch, args.epochs, args.lr, args.lr_final_ratio)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)  

        x = model.sample(total_batch_size, beta_indices)
        log_probs = model(x, beta_indices) 
        
        with torch.no_grad():
            cfgs = patch_to_config(x, args.L, args.px, args.py)
            energy = ising_energy(2.0 * cfgs - 1, pbdc=False)
            per_sample_loss = log_probs + current_betas * energy
            reshaped_loss = per_sample_loss.view(num_temps, samples_per_temp)
            baseline = reshaped_loss.mean(dim=1, keepdim=True)
            advantages = (per_sample_loss - baseline.repeat_interleave(samples_per_temp))

        loss_per_temp = (log_probs * advantages).view(num_temps, samples_per_temp).mean(dim=1)
        loss_reinforce = loss_per_temp.sum()

        loss_reinforce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if args.use_lr_scheduler:
            pbar.set_postfix({"lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

    if args.save_model:
        print("Saving model...\n")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "start_epoch": epoch + 1,
                "betas": betas,
            },
            os.path.join(args.path, "model_multitemp.pt"),
        )
     

def main():
    torch.manual_seed(args.seed)

    if not os.path.exists(args.path):
        os.makedirs(args.path)
    config_dict = vars(args).copy()
    config_dict["betas"] = BETAS
    config_dict["training_mode"] = "multitemp_all_beta_embedding"
    with open(os.path.join(args.path, "config_multitemp.yaml"), "w") as f:
        yaml.dump(config_dict, f)
    
    config = TransformerConfig(
        beta_dim = args.beta_dim, 
        phy_dim=2 ** (args.px * args.py),
        max_len=(args.L // args.px) * (args.L // args.py),
        emb_dim=args.emb_dim,
        mlp_dim=args.mlp_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        use_bias=args.use_bias,
        device=args.device,
        max_dependence=args.L // args.px,
        use_flash_attn=args.use_flash_attn,
    )
        

    model = Transformer(config).to(args.device)
    
    # Flash Attention requires fp16 or bf16
    if args.use_flash_attn:
        print("Converting model to bfloat16 for Flash Attention...")
        model = model.to(torch.bfloat16)
    
    if hasattr(torch, 'compile') and args.device == 'cuda':
        print("Compiling model with torch.compile...")
        model = torch.compile(model, mode="reduce-overhead")
    optimizer = torch.optim.AdamW(model.parameters(), lr = args.lr)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {num_params}")
    print(model)
    if args.load_model:
        model_path = os.path.join(args.path, "model_multitemp.pt")
        checkpoint = torch.load(model_path, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = checkpoint["start_epoch"]
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Model loaded from {model_path}")
    else:
        start_epoch = 1
        print("Training from scratch")

    train_multitemp_all(args, model, optimizer, start_epoch, BETAS)
    evaluate_all_temps(args, model, BETAS)

if __name__ == "__main__":
        main()