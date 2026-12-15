"""
Build the cached sample pool for the XY anchor ensemble.

Identical in structure to build_sample_pool_ddp.py in the Ising experiments: for
every anchor we draw M samples and store, for each sample, its energy and the
vector of cross-anchor log-likelihoods log q(x | beta_k') for all k'. The
reweighting stage then needs no further network evaluations.

Configurations are stored as float16 angles, which is enough to recompute
observables; energies and log-likelihoods -- the quantities the estimator is
actually a function of -- are kept in float32/float64.
"""

import argparse
import math
import os
import numpy as np
import torch

from hamiltonian_xy import XYHamiltonian
from model_xy import XYARMultiTemp, ReflectionSymmetrized


class XYSamplePoolBuilder:
    def __init__(self, model_path, device="cuda:7"):
        self.model_path = model_path
        self.device = torch.device(device)
        self.model = None
        self.betas = None
        self.cfg = None
        self.J = 1.0
        self.reflect = True

    def load_model(self):
        ck = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.betas = list(ck["betas"])
        self.cfg = ck["model_config"]
        self.J = ck.get("J", 1.0)
        self.reflect = ck.get("reflect", True)

        base = XYARMultiTemp(
            L=self.cfg["L"], beta_bins=len(self.betas),
            n_mixture=self.cfg["n_mixture"], token_dim=self.cfg["token_dim"],
            pos_dim=self.cfg["pos_dim"], n_layers=self.cfg["n_layers"],
            n_heads=self.cfg["n_heads"], device=str(self.device))
        base.load_state_dict(ck["model_state_dict"])
        base.eval()
        self.model = ReflectionSymmetrized(base) if self.reflect else base
        print(f"Loaded L={self.cfg['L']}, K={len(self.betas)} anchors, "
              f"n_mixture={self.cfg['n_mixture']}, reflect={self.reflect}, J={self.J}")
        return self.model

    @torch.no_grad()
    def build(self, samples_per_beta=10000, batch_size=500):
        if self.model is None:
            self.load_model()
        L = self.cfg["L"]
        K = len(self.betas)
        ham = XYHamiltonian(L=L, device=self.device, J=self.J)
        n_free = ham.n_free
        total = K * samples_per_beta

        energies = np.zeros(total, dtype=np.float64)
        logp = np.zeros((total, K), dtype=np.float64)
        m2 = np.zeros(total, dtype=np.float64)
        configs = np.zeros((total, n_free), dtype=np.float16)

        gi = 0
        for bi, beta in enumerate(self.betas):
            print(f"  anchor {bi:3d} beta={beta:.4f}: ", end="", flush=True)
            done = 0
            while done < samples_per_beta:
                bs = min(batch_size, samples_per_beta - done)
                idx = torch.full((bs,), bi, dtype=torch.long, device=self.device)
                ang = self.model.sample(bs, idx)
                E = ham.energy_from_free(ang)
                pin = torch.zeros(bs, 1, device=self.device)
                mm = ham.magnetization_sq(torch.cat([pin, ang], 1))

                energies[gi:gi + bs] = E.double().cpu().numpy()
                m2[gi:gi + bs] = mm.double().cpu().numpy()
                configs[gi:gi + bs] = ang.cpu().numpy().astype(np.float16)
                for k in range(K):
                    kidx = torch.full((bs,), k, dtype=torch.long, device=self.device)
                    logp[gi:gi + bs, k] = self.model.log_prob(ang, kidx).double().cpu().numpy()

                gi += bs
                done += bs
            print(f"{done} samples")

        return {
            "energies": energies,
            "log_probs_matrix": logp,
            "betas": np.array(self.betas, dtype=np.float64),
            "m2": m2,
            "configs": configs,
            "L": np.array(L),
            "J": np.array(self.J),
        }

    @staticmethod
    def save(pool, path):
        np.savez_compressed(path, **pool)
        print(f"Saved {path} ({os.path.getsize(path)/1024/1024:.1f} MB)")

    @staticmethod
    def load(path):
        d = np.load(path, allow_pickle=True)
        pool = {k: d[k] for k in d.files}
        print(f"Loaded {path}: {len(pool['energies'])} samples, "
              f"K={pool['log_probs_matrix'].shape[1]}")
        return pool


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:7")
    p.add_argument("--samples_per_beta", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=500)
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()

    b = XYSamplePoolBuilder(args.model_path, args.device)
    pool = b.build(args.samples_per_beta, args.batch_size)
    out = args.output or os.path.join(os.path.dirname(args.model_path) or ".",
                                      "xy_sample_pool.npz")
    b.save(pool, out)


if __name__ == "__main__":
    main()
