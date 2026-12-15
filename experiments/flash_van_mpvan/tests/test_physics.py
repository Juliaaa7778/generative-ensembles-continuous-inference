import numpy as np
import unittest
import tempfile
from pathlib import Path
from scipy.special import logsumexp
from wpe_van.physics import WPE,bits_from_ids,enumerate_delta,exact_thermo,anchors_from_distance,choose_anchors


def test_wpe_energy_ground_symmetry_and_roundtrip(tmp_path):
    ins=WPE.generate(8,.25,7)
    bits=bits_from_ids(np.arange(256),8)
    spins=2*bits.astype(float)-1
    dense=-.5*np.einsum('bi,ij,bj->b',spins,ins.J,spins)
    delta=enumerate_delta(ins,batch=17)
    np.testing.assert_allclose(ins.energy(bits),dense,atol=2e-14)
    np.testing.assert_allclose(delta+ins.e0,dense,atol=2e-14)
    np.testing.assert_allclose(ins.energy(bits),ins.energy(1-bits),atol=2e-14)
    np.testing.assert_allclose(ins.W.T@ins.planted,0,atol=1e-14)
    np.testing.assert_allclose([dense[0],dense[-1],dense.min()],ins.e0,atol=2e-14)
    ins.save(tmp_path/'i.npz')
    assert WPE.load(tmp_path/'i.npz').digest==ins.digest
    with np.testing.assert_raises(ValueError): WPE.generate(20,.07)


def test_exact_against_direct_partition_and_finite_difference():
    ins=WPE.generate(8,.25,3); d=enumerate_delta(ins); e=d+ins.e0
    for beta in [.25,2.,50.,100.]:
        r=exact_thermo(d,ins.e0,8,beta)
        lp=-beta*e; lz=logsumexp(lp); p=np.exp(lp-lz)
        assert abs(r['logZ']-lz)<1e-12
        assert abs(r['U']-p@e)<1e-12
        assert abs(r['Cv']-beta**2*(p@((e-p@e)**2)))<1e-11
    beta=.8; h=1e-4
    r=exact_thermo(d,ins.e0,8,beta)
    lminus=exact_thermo(d,ins.e0,8,beta-h)['logZ']
    lplus=exact_thermo(d,ins.e0,8,beta+h)['logZ']
    assert abs((lplus-lminus)/(2*h)+r['U'])<1e-7
    assert abs((lplus-2*r['logZ']+lminus)/h**2-r['var_E'])<1e-6
    assert exact_thermo(d,ins.e0,8,0)['logZ']==8*np.log(2)
    shifted=exact_thermo(d,ins.e0+17,8,beta)
    assert abs(shifted['F']-r['F']-17)<1e-12
    assert shifted['Cv']==r['Cv']


def test_anchors_keep_endpoints_and_actual_distance():
    g=np.linspace(.25,2,101); d=2*(g-g[0])
    a=anchors_from_distance(g,d,1.)
    np.testing.assert_allclose(a,[.25,.75,1.25,1.75,2])
    np.testing.assert_allclose(anchors_from_distance(g,d,10),[.25,2])
    with np.testing.assert_raises(ValueError): anchors_from_distance(g,d,0)
    ins=WPE.generate(8,.25,0); delta=enumerate_delta(ins)
    a=choose_anchors(delta,ins.e0,8,.25,2,.2,129)
    b=choose_anchors(delta,ins.e0,8,.25,2,.2,257)
    np.testing.assert_allclose(a['betas'],b['betas'],atol=1e-4)


class PhysicsTests(unittest.TestCase):
    def test_energy(self):
        with tempfile.TemporaryDirectory() as d:
            test_wpe_energy_ground_symmetry_and_roundtrip(Path(d))
    def test_partition(self):
        test_exact_against_direct_partition_and_finite_difference()
    def test_anchors(self):
        test_anchors_keep_endpoints_and_actual_distance()

if __name__ == '__main__':
    unittest.main()
