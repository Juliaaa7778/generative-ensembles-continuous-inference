import unittest,tempfile
from pathlib import Path
import numpy as np
from wpe_van.estimation import validate_pool
from run_budget import subset_pool

class BudgetRunnerTests(unittest.TestCase):
    def test_nested_subset_preserves_source_order_and_independence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);n=8;k=3
            pool={'bits':np.zeros((n,2),np.int8),'source':np.repeat(np.arange(k),[3,3,2]),
                  'logq':np.arange(n*k,dtype=float).reshape(n,k),'energy':np.arange(n,dtype=float),
                  'seed':np.array(7),'instance_hash':np.array('i'),'proposal_hash':np.array('p'),
                  'components':np.array('c'),'models':np.array('m')}
            np.savez(p/'full.npz',**pool);subset_pool(p/'full.npz',p/'small.npz',2)
            with np.load(p/'small.npz',allow_pickle=False) as f:q={x:f[x] for x in f.files}
            self.assertEqual(q['logq'].shape,(6,3));self.assertEqual(q['seed'],100009)
            np.testing.assert_array_equal(q['source'],[0,0,1,1,2,2]);validate_pool(q)

if __name__=='__main__':unittest.main()
