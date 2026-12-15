import os
import torch
import numpy as np
import yaml

from model_pbc_1row_sliding import Transformer, TransformerConfig, beta_to_idx
from utils import ising_energy, patch_to_config


class SamplePoolBuilder:

    def __init__(self, args):
        self.args = args
        self.path = args.path
        self.device = args.device
        self.model = None
        self.cfg = None
    
    def load_model_from_yaml(self):
        """Load model from YAML configuration file"""
        config_path = os.path.join(self.path, "config_multitemp.yaml")
        model_path = os.path.join(self.path, "model_multitemp.pt")
        
        # Read YAML config
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        
        print(f"Config loaded from {config_path}")
        
        # Build TransformerConfig from YAML
        L = cfg["L"]
        px = cfg["px"]
        py = cfg["py"]
        
        config = TransformerConfig(
            beta_dim=cfg["beta_dim"],
            phy_dim=2 ** (px * py),
            max_len=(L // px) * (L // py),
            emb_dim=cfg["emb_dim"],
            mlp_dim=cfg["mlp_dim"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            use_bias=cfg["use_bias"],
            device=self.device,  # device still from command line for easy GPU switching
            max_dependence=L // px,
        )
        
        model = Transformer(config).to(self.device)
        checkpoint = torch.load(model_path, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        
        print(f"Model loaded from {model_path}")
        self.model = model
        self.cfg = cfg
        return self.model, self.cfg

    @torch.no_grad()
    def build_sample_pool(self, betas, samples_per_beta=10000):

        if self.model is None:
            self.load_model_from_yaml()

        L = self.cfg["L"]
        px = self.cfg["px"]
        py = self.cfg["py"]
        K = len(betas)

        total_samples = K * samples_per_beta
        print(f"Building sample pool with {len(betas)} temperatures, {samples_per_beta} samples each...")
        print(f"Total samples: {total_samples}")

        all_energies = np.zeros(total_samples, dtype=np.float32) 
        all_log_probs_matrix = np.zeros((total_samples, K), dtype=np.float32)
        all_configs = np.zeros((total_samples, L, L), dtype=np.int8)

        batch_size = 1000
        n_batches = samples_per_beta // batch_size
        global_idx = 0

        beta_indices = [beta_to_idx(b) for b in betas]

        for b_idx, beta in enumerate(betas):
            print(f"Generating for beta={beta}...")
            target_beta_idx = beta_to_idx(beta) 

            for _ in range(n_batches):
                x = self.model.sample(batch_size, target_beta_idx)
                cfgs = patch_to_config(x, L, px, py)
                energy = ising_energy(2.0 * cfgs - 1, pbdc=True)
                all_energies[global_idx:global_idx+batch_size] = energy.cpu().numpy()
                all_configs[global_idx:global_idx+batch_size] = cfgs.cpu().numpy()

                for k in range(K):
                    k_beta_idx_tensor = torch.full((batch_size,), beta_indices[k], dtype=torch.long, device=self.device)
                    log_p_k = self.model(x, k_beta_idx_tensor)
                    all_log_probs_matrix[global_idx:global_idx+batch_size, k] = log_p_k.cpu().numpy()

                global_idx += batch_size
  
        pool = {
            'energies': all_energies,
            'betas': np.array(betas),
            'log_probs_matrix': all_log_probs_matrix,
            'configs': all_configs
        }
        return pool

    def save_sample_pool(self, pool, save_path=None):
        if save_path is None:
            save_path = os.path.join(self.path, "sample_pool.npz")
        np.savez_compressed(
            save_path,
            energies=pool['energies'],
            betas=pool['betas'],
            log_probs_matrix=pool['log_probs_matrix'],
            configs=pool['configs']
        )
        print(f"Sample pool saved to {save_path}")

    @staticmethod
    def load_sample_pool(load_path):
        data = np.load(load_path)
        pool = {
            'energies': data['energies'],
            'betas': data['betas'],
            'log_probs_matrix': data['log_probs_matrix'],
            'configs': data['configs']
        }
        print(f"Sample pool loaded, total samples: {len(pool['energies'])}")
        return pool
    
