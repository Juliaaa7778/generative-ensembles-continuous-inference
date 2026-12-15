"""Cache a reproducible pool from the unchanged 3D field trained network."""
import argparse
from pathlib import Path
import numpy as np
import torch
from amis_3d import build_pool
from hamiltonian_ising3d import Ising3DHamiltonian
from model_ising3d import Ising3DFlashARModelPatch

p=argparse.ArgumentParser();p.add_argument('--out',required=True)
p.add_argument('--device',default='cuda:6');a=p.parse_args()
torch.set_num_threads(1)
torch.manual_seed(20261011);torch.cuda.manual_seed_all(20261011)
ck=torch.load('out/L4_field/model.pt',map_location=a.device,weights_only=False)
ta=argparse.Namespace(**ck['args']);device=torch.device(a.device)
ham=Ising3DHamiltonian(ta.L,device,ta.boundary)
model=Ising3DFlashARModelPatch(L=ta.L,beta_bins=len(ck['K']),M=2,
    patch_size=ta.patch_size,token_dim=ta.token_dim,pos_dim=ta.pos_dim,
    n_layers=ta.n_layers,n_heads=ta.n_heads,device=a.device).to(device)
model.load_state_dict(ck['model']);model.eval()
pool=build_pool(model,ham,ck['K'],ck['B'],4000,2000,ta.z2,
    ta.L,ta.patch_size,device)
pool.update(anchors=np.column_stack([ck['K'],ck['B']]),seed=np.array(20261011))
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
np.savez_compressed(a.out,**pool)
print('Saved reproducible 3D field pool',a.out,flush=True)
