import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
from wpe_van.model import WPEModel,ModelConfig
from wpe_van.physics import WPE,bits_from_ids,enumerate_delta,exact_thermo
from wpe_van.exact_model import enumerate_model_logq,distribution_metrics

class ExactModelTests(unittest.TestCase):
    def test_full_state_symmetry_matches_direct_probabilities(self):
        torch.set_num_threads(1)
        for z2 in [False,True]:
            torch.manual_seed(123)
            model=WPEModel(ModelConfig(n=4,beta_bins=2,token_dim=4,pos_dim=4,layers=1,heads=1,z2=z2)).double()
            logq=enumerate_model_logq(model,2,batch=5)
            bits=torch.tensor(bits_from_ids(np.arange(16),4),dtype=torch.long)
            for k in range(2):
                direct=model.log_prob(bits,torch.full((16,),k)).detach().numpy()
                np.testing.assert_allclose(logq[:,k],direct,rtol=0,atol=2e-14)
                self.assertAlmostEqual(np.exp(logq[:,k]).sum(),1.,places=13)

    def test_vfe_and_coverage_against_known_distribution(self):
        ins=WPE.generate(4,.5,0); delta=enumerate_delta(ins); beta=3.
        logp=-beta*delta-logsumexp(-beta*delta)
        exact=distribution_metrics(logp,delta,ins.e0,4,beta)
        self.assertLess(abs(exact['vfe_gap']),1e-14)
        self.assertEqual(exact['undercovered_exact_mass_ratio_lt_0p5'],0.)
        logq=np.full(16,-np.log(16.))
        measured=distribution_metrics(logq,delta,ins.e0,4,beta)
        reference=float(np.mean(delta+ins.e0+logq/beta))
        self.assertAlmostEqual(measured['vfe_F'],reference,places=13)
        self.assertGreater(measured['vfe_gap'],0)
        with self.assertRaises(ValueError): distribution_metrics(logq+1.,delta,ins.e0,4,beta)

if __name__=='__main__': unittest.main()
