"""GPU correctness gate and short timing pilot; no other GPUs are used."""
import json,time
from pathlib import Path
import numpy as np
import torch
from wpe_van.model import ModelConfig,WPEModel
from wpe_van.physics import WPE
from wpe_van.training import configure_torch,energy_torch,reinforce_loss
configure_torch()
torch.manual_seed(123)
ins=WPE.generate(); w=torch.tensor(ins.W,device='cuda:0',dtype=torch.float64)
rows=[]
for width,layers in [(64,2),(64,3),(128,2)]:
    m=WPEModel(ModelConfig(n=20,beta_bins=6,token_dim=width//4,pos_dim=width*3//4,layers=layers,heads=4,z2=True)).cuda()
    idx=torch.arange(6,device='cuda:0').repeat_interleave(128)
    beta=torch.linspace(50,100,6,device='cuda:0')[idx].double()
    x,draw=m.sample(idx,return_base_logprob=True)
    discrepancy=(draw-m.base_log_prob(x,idx)).abs().max().item()
    assert discrepancy<2e-5,discrepancy
    zerr=(m.log_prob(x,idx)-m.log_prob(1-x,idx)).abs().max().item()
    assert zerr<2e-6,zerr
    opt=torch.optim.Adam(m.parameters(),lr=.001)
    times=[]
    for it in range(35):
        torch.cuda.synchronize(); start=time.perf_counter()
        x=m.sample(idx); lp=m.log_prob(x,idx); e=energy_torch(x,w,ins.e0)
        loss=reinforce_loss(lp,e,beta,6,128)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
        torch.cuda.synchronize(); times.append(time.perf_counter()-start)
    row={'width':width,'layers':layers,'parameters':m.parameter_count,'batch_per_anchor':128,'anchors':6,
         'cached_vs_full_logprob_max_abs':discrepancy,'z2_error':zerr,
         'median_step_seconds':float(np.median(times[5:])),'gpu_name':torch.cuda.get_device_name(0)}
    rows.append(row); print(json.dumps(row),flush=True)
    del m,opt
Path('runs/gpu_benchmark.json').write_text(json.dumps(rows,indent=2))
