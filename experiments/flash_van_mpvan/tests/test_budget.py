import unittest,itertools
import numpy as np
import torch
from wpe_van.physics import bits_from_ids
from wpe_van.estimation import stratified_estimate
from wpe_van.budget import bits_to_ids,counts_from_ids,count_estimate,allocate_weights,histogram_resample,count_resampled_estimate

class BudgetTests(unittest.TestCase):
    def test_state_id_roundtrip_and_nested_counts(self):
        ids=np.arange(256,dtype=np.uint32)
        np.testing.assert_array_equal(bits_to_ids(bits_from_ids(ids,8)),ids)
        samples=np.array([[0,1,1,3],[2,2,3,3]])
        counts=counts_from_ids(samples,4)
        np.testing.assert_array_equal(counts,[[1,2,0,1],[0,0,2,2]])
        self.assertTrue(np.all(counts_from_ids(samples[:,:2],4)<=counts))

    def test_compression_matches_expanded_estimator_and_se(self):
        q=np.array([[.4,.1],[.3,.2],[.2,.3],[.1,.4]])
        ids=np.array([[0,1,1,3,2,0],[2,2,3,3,1,0]]);e=np.array([-.8,-.4,.2,.6]);a=np.array([.35,.65])
        counts=np.stack([counts_from_ids(ids[:,:n],4) for n in [3,6]])
        result=count_estimate(torch.tensor(counts,dtype=torch.float64),torch.tensor(e),torch.tensor(np.log(q)),2.,torch.tensor(a))
        for i,n in enumerate([3,6]):
            flat=ids[:,:n].reshape(-1);pool={'energy':e[flat],'logq':np.log(q[flat]),'source':np.repeat([0,1],n)}
            ref=stratified_estimate(pool,2.,a)
            self.assertAlmostEqual(float(result['F'][i]),ref['F'],places=13)
            self.assertAlmostEqual(float(result['F_se_conditional'][i]),ref['logZ_se_conditional']/2.,places=13)

    def test_resampling_law_and_source_matched_denominator(self):
        rng=np.random.default_rng(7);c=np.array([2,0,3]);observed=[]
        for _ in range(6000):
            ids,selected=histogram_resample(c,3,rng);observed.append(selected[0])
        self.assertAlmostEqual(np.mean(observed),3*2/5,delta=.025)
        self.assertAlmostEqual(np.var(observed),3*.4*.6*(5-3)/(5-1),delta=.025)
        counts=np.array([[4,3,2,1],[1,2,3,4]]);q=counts.T/10;e=np.array([-.5,0,.3,.7]);quota=np.array([10,10])
        measured=count_resampled_estimate(counts,e,np.log(q),1.3,quota,rng)
        exact=-np.log(np.exp(-1.3*e).sum())/1.3
        self.assertAlmostEqual(measured,exact,places=13)
        allocation=allocate_weights([.1,.2,.7],101)
        self.assertEqual(allocation.sum(),101)
        self.assertTrue(np.all(abs(allocation/101-[.1,.2,.7])<=1/101))

if __name__=='__main__':unittest.main()
