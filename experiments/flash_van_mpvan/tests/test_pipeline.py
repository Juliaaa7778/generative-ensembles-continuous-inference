import unittest
from pathlib import Path
import tempfile
import numpy as np
import torch
from wpe_van.physics import WPE,enumerate_delta,bits_from_ids
from wpe_van.model import ModelConfig,WPEModel,checkpoint_payload
from wpe_van.estimation import build_pool,evaluate_pools,mixture_log_prob

class PipelineTests(unittest.TestCase):
    def test_rerun_preserves_existing_experiment_before_any_write(self):
        from argparse import Namespace
        from run_experiment import run
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'status.json').write_text('{"state":"complete"}')
            (root/'settings.json').write_text('{"original":true}')
            before={p.name:p.read_bytes() for p in root.iterdir()}
            with self.assertRaises(FileExistsError):
                run(Namespace(out=d,experiment='nonexistent-input'))
            self.assertEqual(before,{p.name:p.read_bytes() for p in root.iterdir()})

    def test_ensemble_pool_independence_exact_reference_and_hash_guards(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); ins=WPE.generate(4,.5,4); ins.save(root/'instance.npz')
            np.savez(root/'exact.npz',delta=enumerate_delta(ins),e0=ins.e0,n=4,instance_hash=ins.digest)
            ckpts=[]; cols=[]; bits=torch.tensor(bits_from_ids(np.arange(16),4),dtype=torch.long)
            for seed in [3,7]:
                torch.manual_seed(seed)
                m=WPEModel(ModelConfig(n=4,beta_bins=2,token_dim=4,pos_dim=4,layers=1,heads=1))
                path=root/f'm{seed}.pt'; torch.save(checkpoint_payload(m,[.25,2.],ins.digest,model_seed=seed,step=0),path)
                ckpts.append(path)
                for k in range(2): cols.append(m.log_prob(bits,torch.full((16,),k)).detach().numpy())
            mix=mixture_log_prob(np.stack(cols,axis=1),np.ones(4)/4)
            self.assertLess(abs(np.exp(mix).sum()-1),2e-6)
            pilot=build_pool(root/'instance.npz',ckpts,200,root/'pilot.npz',11,'cpu',128)
            ev=build_pool(root/'instance.npz',ckpts,1000,root/'eval.npz',12,'cpu',128)
            self.assertEqual(ev['logq'].shape,(4000,4))
            self.assertEqual(str(pilot['proposal_hash']),str(ev['proposal_hash']))
            result=evaluate_pools(root/'pilot.npz',root/'eval.npz',root/'exact.npz',[.25,1.,2.],root/'results.csv',5000,500)
            self.assertLess(result['max_relerr'],.1)
            self.assertTrue(result['independent_pilot'])
            with self.assertRaises(ValueError):
                evaluate_pools(root/'eval.npz',root/'eval.npz',root/'exact.npz',[1.],root/'bad.csv')
            ev['instance_hash']=np.array('wrong'); np.savez(root/'badpool.npz',**ev)
            with self.assertRaises(ValueError):
                evaluate_pools(root/'pilot.npz',root/'badpool.npz',root/'exact.npz',[1.],root/'bad.csv')

if __name__=='__main__': unittest.main()
