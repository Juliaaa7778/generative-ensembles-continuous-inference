#!/usr/bin/env python3
"""
Cache one sample pool per anchor for the field Ising model.

What gets stored, and why. AMIS over a two-parameter family needs, for every
cached configuration, (a) the log-density under every anchor proposal and
(b) the sufficient statistics, because the target at any (K, B) is
    log p~(s) = K*S2(s) + B*S1(s)
and nothing else. Storing (S2, S1) instead of the configurations means a
target at an arbitrary (K, B) costs no network evaluation at all -- the whole
plane is reachable from the cache. Configurations are stored too, so
magnetisation-type observables can be recomputed later without a rebuild.
"""

import argparse
import os

import numpy as np
import torch

from hamiltonian_field import FieldIsingHamiltonian
from model_ising import IsingFlashARModelPatchMultiTemp, unpatch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--samples_per_anchor", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=1000)
    ap.add_argument("--device", type=str, default="cuda:5")
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--store_spins", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    dev = torch.device(args.device)
    # weights_only=False: our own checkpoint carries the numpy anchor array.
    ck = torch.load(args.model_path, map_location=dev, weights_only=False)
    targs, anchors = ck["args"], np.atleast_2d(ck["anchors"])
    L, p = targs["L"], targs["patch_size"]
    n_anchor = anchors.shape[0]

    model = IsingFlashARModelPatchMultiTemp(
        L=L, beta_bins=n_anchor, M=2, patch_size=p,
        token_dim=targs["token_dim"], pos_dim=targs["pos_dim"],
        n_layers=targs["n_layers"], n_heads=targs["n_heads"],
        device=str(dev)).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    ham = FieldIsingHamiltonian(L, dev, targs["boundary"])
    M = args.samples_per_anchor

    S2 = np.empty((n_anchor, M), dtype=np.float64)
    S1 = np.empty((n_anchor, M), dtype=np.float64)
    # log q_j(x) for x drawn from anchor k -- the full cross table AMIS needs.
    LOGQ = np.empty((n_anchor, M, n_anchor), dtype=np.float64)
    SP = np.empty((n_anchor, M, L * L), dtype=np.int8) if args.store_spins else None

    with torch.no_grad():
        for k in range(n_anchor):
            done = 0
            while done < M:
                nb = min(args.batch_size, M - done)
                ii = torch.full((nb,), k, dtype=torch.long, device=dev)
                tok = model.sample(nb, ii)
                spins = unpatch(tok, L, p).float() * 2 - 1
                s2, s1 = ham.stats(spins)
                sl = slice(done, done + nb)
                S2[k, sl] = s2.double().cpu().numpy()
                S1[k, sl] = s1.double().cpu().numpy()
                for j in range(n_anchor):
                    jj = torch.full((nb,), j, dtype=torch.long, device=dev)
                    LOGQ[k, sl, j] = model.log_prob(tok, jj).double().cpu().numpy()
                if SP is not None:
                    SP[k, sl] = spins.cpu().numpy().astype(np.int8)
                done += nb
            print(f"anchor {k+1}/{n_anchor}  K={anchors[k,0]:.4f} "
                  f"B={anchors[k,1]:+.4f}  done", flush=True)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out = dict(anchors=anchors, S2=S2, S1=S1, logq=LOGQ, L=L,
               boundary=targs["boundary"], samples_per_anchor=M)
    if SP is not None:
        out["spins"] = SP
    np.savez_compressed(args.output, **out)
    print("pool written to", args.output)


if __name__ == "__main__":
    main()
