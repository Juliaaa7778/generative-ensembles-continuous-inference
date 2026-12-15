import itertools,unittest
import numpy as np
from wpe_van.exact_mixture import exact_stratified_variance

class ExactMixtureTests(unittest.TestCase):
    def test_variance_matches_all_possible_stratified_batches(self):
        q=np.array([[.8,.3],[.2,.7]]);p=np.array([.65,.35]);a=np.array([.4,.6]);counts=np.array([1,2])
        expected=exact_stratified_variance(np.log(q),np.log(p),a,counts)
        mix=q@a;mean=0.;second=0.
        for x,y,z in itertools.product(range(2),repeat=3):
            mass=q[x,0]*q[y,1]*q[z,1]
            value=a[0]*p[x]/mix[x]+a[1]/2*(p[y]/mix[y]+p[z]/mix[z])
            mean+=mass*value;second+=mass*value**2
        self.assertAlmostEqual(mean,1.,places=14)
        self.assertAlmostEqual(expected['relative_Z_expectation'],mean,places=14)
        self.assertAlmostEqual(expected['relative_Z_variance'],second-mean**2,places=14)

    def test_perfect_proposal_zero_variance_and_zero_alpha(self):
        p=np.array([.2,.8]);q=np.column_stack([p,[.7,.3]])
        result=exact_stratified_variance(np.log(q),np.log(p),[1.,0.],[10,10])
        self.assertLess(result['relative_Z_variance'],1e-28)
        self.assertEqual(result['undercovered_exact_mass_ratio_lt_0p1'],0.)

    def test_identical_extra_seeds_do_not_reduce_fixed_budget_variance(self):
        q=np.array([[.8,.3],[.2,.7]]);p=np.array([.65,.35])
        original=exact_stratified_variance(np.log(q),np.log(p),[.5,.5],[60,60])
        repeated=exact_stratified_variance(np.log(np.tile(q,(1,3))),np.log(p),np.ones(6)/6,np.full(6,20))
        self.assertAlmostEqual(original['relative_Z_variance'],repeated['relative_Z_variance'],places=15)

if __name__=='__main__': unittest.main()
