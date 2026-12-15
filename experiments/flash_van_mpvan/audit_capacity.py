"""Audit completed comparison artifacts and confirm original baseline hashes."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from wpe_van.physics import WPE
from wpe_van.model import load_model
from wpe_van.estimation import load_pool
from wpe_van.training import configure_torch

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def audit(root='runs/capacity_v1',device='cpu'):
    configure_torch();root=Path(root);status=json.loads((root/'status.json').read_text())
    if status['state']!='complete': raise ValueError('experiment is not complete')
    ins=WPE.load('runs/instance0/instance.npz');result={'models':[],'pools':[],'baseline_unchanged':False}
    for path,sha in json.loads((root/'original_baseline_hashes.json').read_text()).items():
        if digest(path)!=sha: raise AssertionError(f'baseline modified: {path}')
    result['baseline_unchanged']=True
    for info in status['models']:
        m,c=load_model(info['checkpoint'],device,ins.digest)
        gen=torch.Generator(device=device).manual_seed(98241)
        idx=torch.arange(6,device=device).repeat_interleave(32)
        with torch.no_grad():
            x,draw=m.sample(idx,generator=gen,return_base_logprob=True)
            discrepancy=float((draw-m.base_log_prob(x,idx)).abs().max())
            sym=float((m.log_prob(x,idx)-m.log_prob(1-x,idx)).abs().max())
            lp=m.log_prob(x,idx).double()
            m.double();fp_delta=float((lp-m.log_prob(x,idx)).abs().max())
        if discrepancy>3e-5 or sym>1e-8: raise AssertionError('sampling/likelihood discrepancy')
        result['models'].append({'width':info['width'],'seed':info['seed'],
                                 'cached_full_max_difference':discrepancy,'z2_difference':sym,
                                 'fp32_fp64_max_logprob_difference':fp_delta})
    for group,paths in status['groups'].items():
        for path in paths:
            base=Path(path);pilot=load_pool(base/'pilot.npz');ev=load_pool(base/'evaluation.npz')
            assert int(pilot['seed'])!=int(ev['seed'])
            assert str(pilot['instance_hash'])==str(ev['instance_hash'])==ins.digest
            assert len(pilot['energy'])==36000 and len(ev['energy'])==90000
            err=float(np.max(abs(ins.energy(ev['bits'])-ev['energy'])))
            assert err<1e-12
            result_array=np.genfromtxt(base/'results.csv',delimiter=',',names=True)
            assert len(result_array)==101
            assert all(np.all(np.isfinite(result_array[key])) for key in result_array.dtype.names)
            meta=json.loads((base/'results.json').read_text());alpha=np.asarray(meta['alphas'])
            assert np.all(alpha>=0) and np.max(abs(alpha.sum(1)-1))<1e-12
            result['pools'].append({'group':group,'path':path,'energy_error':err,'evaluation_samples':len(ev['energy'])})
    (root/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/capacity_v1');p.add_argument('--device',default='cpu')
    a=p.parse_args();audit(a.run,a.device)
