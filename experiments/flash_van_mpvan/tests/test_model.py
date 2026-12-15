import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from wpe_van.model import ModelConfig,WPEModel,checkpoint_payload,load_model
from wpe_van.physics import bits_from_ids

torch.set_num_threads(1)

class ModelTests(unittest.TestCase):
    def make(self,z2=True):
        torch.manual_seed(17)
        return WPEModel(ModelConfig(n=5,beta_bins=2,token_dim=4,pos_dim=12,layers=2,heads=2,z2=z2)).double()

    def test_exact_normalization_and_z2(self):
        bits=torch.tensor(bits_from_ids(np.arange(32),5),dtype=torch.long)
        for z2 in [False,True]:
            m=self.make(z2)
            for k in range(2):
                idx=torch.full((32,),k,dtype=torch.long)
                lp=m.log_prob(bits,idx)
                self.assertLess(abs(lp.exp().sum().item()-1),2e-14)
                if z2: torch.testing.assert_close(lp,m.log_prob(1-bits,idx),atol=1e-14,rtol=0)

    def test_causality(self):
        m=self.make(False)
        bits=torch.randint(2,(10,5)); idx=torch.zeros(10,dtype=torch.long)
        for pos in range(5):
            changed=bits.clone(); changed[:,pos:]=1-changed[:,pos:]
            torch.testing.assert_close(m.conditional_logits(bits,idx)[:,:pos+1],
                                       m.conditional_logits(changed,idx)[:,:pos+1],atol=1e-14,rtol=0)

    def test_cached_sampling_matches_likelihood(self):
        m=self.make(False)
        idx=torch.arange(2).repeat_interleave(64)
        for cached in [False,True]:
            x,draw_lp=m.sample(idx,cached=cached,return_base_logprob=True)
            torch.testing.assert_close(draw_lp,m.base_log_prob(x,idx),atol=1e-13,rtol=0)

    def test_sampler_distribution(self):
        m=self.make(True)
        idx=torch.zeros(24000,dtype=torch.long)
        x=m.sample(idx)
        ids=(x*(2**torch.arange(5))).sum(1)
        counts=torch.bincount(ids,minlength=32).double()/len(x)
        bits=torch.tensor(bits_from_ids(np.arange(32),5),dtype=torch.long)
        p=m.log_prob(bits,torch.zeros(32,dtype=torch.long)).exp().detach()
        self.assertLess(torch.max(torch.abs(p-counts)).item(),.007)

    def test_score_gradient_is_zero_and_checkpoint(self):
        m=self.make(True)
        bits=torch.tensor(bits_from_ids(np.arange(32),5),dtype=torch.long); idx=torch.zeros(32,dtype=torch.long)
        lp=m.log_prob(bits,idx)
        (lp.exp().detach()*lp).sum().backward()
        self.assertLess(max(p.grad.abs().max().item() for p in m.parameters()),1e-13)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt'
            torch.save(checkpoint_payload(m,[.25,2.],'hash'),path)
            loaded,c=load_model(path,expected_instance='hash')
            self.assertTrue(loaded.config.z2)
            torch.testing.assert_close(loaded.log_prob(bits,idx).double(),lp,atol=1e-6,rtol=0)
            with self.assertRaises(ValueError): load_model(path,expected_instance='other')

if __name__=='__main__': unittest.main()
