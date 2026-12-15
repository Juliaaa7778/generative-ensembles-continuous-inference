import unittest
import numpy as np
from scipy.special import logsumexp
from wpe_van.estimation import mixture_log_prob,mh_alpha,stratified_estimate,resampled_estimate


class EstimationTests(unittest.TestCase):
    def fixture(self):
        # Rational proposals replicated in exact frequencies: no Monte Carlo ambiguity.
        q=np.array([[.6,.1],[.3,.3],[.1,.6]])
        ids=np.concatenate([np.repeat(np.arange(3),[60,30,10]),np.repeat(np.arange(3),[10,30,60])])
        e=np.array([-.8,.1,.9])
        pool={'energy':e[ids],'logq':np.log(q[ids]),'source':np.repeat([0,1],100)}
        return pool,q,e

    def test_stratified_mis_exact_identity_not_wrong_uniform_pool(self):
        pool,q,e=self.fixture()
        beta=1.3; a=np.array([.83,.17]); z=logsumexp(-beta*e)
        out=stratified_estimate(pool,beta,a)
        self.assertAlmostEqual(out['logZ'],z,places=13)
        wrong=logsumexp(-beta*pool['energy']-mixture_log_prob(pool['logq'],a))-np.log(len(pool['energy']))
        self.assertGreater(abs(wrong-z),.05)
        a=np.array([1.,0.])
        self.assertAlmostEqual(stratified_estimate(pool,beta,a)['logZ'],z,places=13)

    def test_mh_stationary_component_mass_and_rejections_counted(self):
        pool,q,e=self.fixture(); beta=1.7
        lw=-beta*pool['energy']-mixture_log_prob(pool['logq'],np.array([.5,.5]))
        p=np.exp(lw-logsumexp(lw)); expected=np.bincount(pool['source'],weights=p)
        a,c,accept=mh_alpha(pool,beta,150000,np.random.default_rng(17),burnin=3000)
        np.testing.assert_allclose(a,expected,atol=.01)
        self.assertEqual(c.sum(),150000)
        self.assertTrue(0<accept<1)

    def test_resampling_source_matching_and_energy_shift(self):
        pool,q,e=self.fixture(); b=.7
        occupancy=np.array([85000,15000]); out=resampled_estimate(pool,b,occupancy,np.random.default_rng(4))
        true=logsumexp(-b*e)
        self.assertLess(abs(out['logZ']-true),.012)
        self.assertEqual(out['n_resampled_entries'],occupancy.sum())
        shifted={**pool,'energy':pool['energy']+15}
        a=np.array([.8,.2])
        self.assertAlmostEqual(stratified_estimate(shifted,b,a)['F']-stratified_estimate(pool,b,a)['F'],15.,places=12)

    def test_nonuniform_component_counts(self):
        pool,q,e=self.fixture()
        ids=np.r_[np.arange(100),np.tile(np.arange(100,200),3)]
        pool={k:v[ids] for k,v in pool.items()}
        a=np.array([.7,.3]); beta=2.
        self.assertAlmostEqual(stratified_estimate(pool,beta,a)['logZ'],logsumexp(-beta*e),places=13)
        rho=np.array([.25,.75]); lw=-beta*pool['energy']-mixture_log_prob(pool['logq'],rho)
        expected=np.bincount(pool['source'],weights=np.exp(lw-logsumexp(lw)))
        alpha,_,_=mh_alpha(pool,beta,100000,np.random.default_rng(6),1000)
        np.testing.assert_allclose(alpha,expected,atol=.015)

if __name__=='__main__': unittest.main()
