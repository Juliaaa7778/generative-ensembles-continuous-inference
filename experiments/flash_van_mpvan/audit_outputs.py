"""Post-run integrity and precision checks, on CPU unless --device is explicit."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from wpe_van.physics import WPE
from wpe_van.model import load_model
from wpe_van.training import configure_torch
from wpe_van.estimation import load_pool


def audit(root,experiment,device):
    configure_torch(); root=Path(root); exp=Path(experiment)
    state=json.loads((root/'status.json').read_text())
    assert state['state']=='complete','experiment not complete'
    ins=WPE.load(exp/'instance.npz'); report={'instance_hash':ins.digest,'models':[],'pools':[]}
    for region in ['warm','cold']:
        for p in sorted((root/region).glob('seed*/final.pt')):
            m,c=load_model(p,device,ins.digest)
            idx=torch.arange(m.config.beta_bins,device=device).repeat_interleave(32)
            gen=torch.Generator(device=device).manual_seed(4321)
            with torch.no_grad():
                x,draw=m.sample(idx,generator=gen,return_base_logprob=True)
                diff=(draw-m.base_log_prob(x,idx)).abs().max().item()
                sym=(m.log_prob(x,idx)-m.log_prob(1-x,idx)).abs().max().item()
            assert diff<3e-5,(str(p),diff)
            assert sym<3e-6,(str(p),sym)
            assert m.config.z2
            summary=json.loads((p.parent/'summary.json').read_text())
            ev=[r for r in summary['evaluation_history'] if r['final_temperature']]
            recent=ev[-3:]
            report['models'].append({'path':str(p),'cached_vs_full_logprob_max_abs':diff,
                         'z2_logprob_error':sym,'parameters':m.parameter_count,'final_step':c['step'],
                         'last_validation_scores':[r['score'] for r in recent],
                         'last_validation_se':[r['score_se'] for r in recent],
                         'last_score_range':float(np.ptp([r['score'] for r in recent]))})
        for path in sorted((root/region).glob('replicate*/evaluation.npz')):
            pool=load_pool(path)
            np.testing.assert_allclose(pool['energy'],ins.energy(pool['bits']),atol=1e-14,rtol=0)
            table=np.genfromtxt(path.parent/'results.csv',delimiter=',',names=True)
            assert np.all(np.isfinite(np.column_stack([table[n] for n in table.dtype.names])))
            for name in ['amis_relerr','uniform_relerr','resampled_relerr']:
                assert np.all(table[name]>=0)
            assert np.all((table['mh_acceptance']>0)&(table['mh_acceptance']<=1))
            meta=json.loads(path.with_name('results.json').read_text())
            a=np.array(meta['alphas']); np.testing.assert_allclose(a.sum(1),1.,atol=2e-15)
            assert np.all(a>=0)
            report['pools'].append({'path':str(path),'samples':len(pool['energy']),
                  'components':pool['logq'].shape[1],'max_energy_roundtrip_error':float(np.max(np.abs(pool['energy']-ins.energy(pool['bits'])))),
                  'result_points':len(table),'mean_nominal_ess_fraction':float(np.mean(table['amis_ess_nominal']/table['n_eval_samples']))})
    (root/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/ensemble_v1');p.add_argument('--experiment',default='runs/instance0');p.add_argument('--device',default='cpu')
    a=p.parse_args();audit(a.run,a.experiment,a.device)
