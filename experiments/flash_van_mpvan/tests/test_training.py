import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from wpe_van.model import WPEModel,ModelConfig
from wpe_van.physics import WPE,bits_from_ids
from wpe_van.training import TrainConfig,anneal_factor,energy_torch,reinforce_loss,train

torch.set_num_threads(1)

class TrainingTests(unittest.TestCase):
    def test_annealing_and_energy(self):
        c=TrainConfig(anneal_steps=100,start_beta=.25)
        self.assertAlmostEqual(anneal_factor(1,c,[50,100])*50,.25)
        self.assertEqual(anneal_factor(100,c,[50,100]),1.)
        self.assertEqual(anneal_factor(1000,c,[50,100]),1.)
        i=WPE.generate(6,1/3,2); x=bits_from_ids(np.arange(64),6)
        e=energy_torch(torch.tensor(x),torch.tensor(i.W),i.e0).numpy()
        np.testing.assert_allclose(e,i.energy(x),atol=1e-14)

    def test_reinforce_gradient_matches_exact_enumerated_objective(self):
        # The score-function identity including q_Z2, verified without sampling noise.
        torch.manual_seed(9)
        m=WPEModel(ModelConfig(n=4,beta_bins=1,token_dim=4,pos_dim=4,layers=1,heads=1)).double()
        ins=WPE.generate(4,.5,0); x=torch.tensor(bits_from_ids(np.arange(16),4),dtype=torch.long)
        idx=torch.zeros(16,dtype=torch.long); e=torch.tensor(ins.energy(x.numpy()))
        lp=m.log_prob(x,idx); value=.7*e+lp
        exact=(lp.exp()*value).sum()
        g1=torch.autograd.grad(exact,tuple(m.parameters()))
        lp=m.log_prob(x,idx); value=(.7*e+lp).detach(); p=lp.detach().exp()
        surrogate=(p*(value-(p*value).sum())*lp).sum()
        g2=torch.autograd.grad(surrogate,tuple(m.parameters()))
        for a,b in zip(g1,g2): torch.testing.assert_close(a,b,atol=1e-13,rtol=1e-10)
        with self.assertRaises(ValueError): reinforce_loss(lp,e,torch.ones_like(e),16,1)

    def test_actual_leave_one_out_loss_unbiased_over_all_batches(self):
        # Enumerate every two-sample minibatch for a two-state model.
        theta=torch.tensor([.4,-.7],dtype=torch.float64,requires_grad=True)
        energies=torch.tensor([-.8,.3],dtype=torch.float64)
        lp=torch.log_softmax(theta,0); p=lp.exp(); beta=.9
        objective=(p*(beta*energies+lp)).sum()
        expected=torch.autograd.grad(objective,theta)[0]
        average=torch.zeros_like(theta)
        for a in range(2):
            for b in range(2):
                lp=torch.log_softmax(theta,0)
                ix=torch.tensor([a,b]); mass=(lp[a]+lp[b]).detach().exp()
                loss=reinforce_loss(lp[ix],energies[ix],torch.full((2,),beta,dtype=torch.float64),1,2)
                average+=mass*torch.autograd.grad(loss,theta)[0]
        torch.testing.assert_close(average,expected,atol=1e-14,rtol=1e-13)

    def test_small_training_and_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); ins=WPE.generate(4,.5,0); ins.save(p/'i.npz')
            result=train(p/'i.npz',[.25,2.],p/'run',
                         ModelConfig(n=4,beta_bins=2,token_dim=4,pos_dim=4,layers=1,heads=1),
                         TrainConfig(steps=3,anneal_steps=2,batch_per_anchor=8,eval_every=3,
                                     eval_samples=64,device='cpu',early_stop=False))
            self.assertEqual(result['completed_steps'],3)
            for f in ['final.pt','best.pt','latest.pt','summary.json','history.jsonl']:
                self.assertTrue((p/'run'/f).exists())

    def test_finetuning_preserves_parent_and_validates_configuration(self):
        from wpe_van.model import checkpoint_payload,load_model
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); ins=WPE.generate(4,.5,0);ins.save(p/'i.npz')
            mc=ModelConfig(n=4,beta_bins=1,token_dim=4,pos_dim=4,layers=1,heads=1)
            model=WPEModel(mc); parent=p/'parent.pt'
            torch.save(checkpoint_payload(model,[2.],ins.digest,step=100,model_seed=7),parent)
            before=parent.read_bytes()
            cfg=TrainConfig(steps=1,anneal_steps=0,batch_per_anchor=8,eval_samples=8,eval_every=1,
                            early_stop=False,device='cpu',seed=7,lr=0.,min_lr=0.)
            train(p/'i.npz',[2.],p/'refine',mc,cfg,initial_checkpoint=parent)
            loaded,c=load_model(p/'refine/final.pt')
            for key,value in model.state_dict().items(): torch.testing.assert_close(loaded.state_dict()[key],value,rtol=0,atol=0)
            self.assertEqual(parent.read_bytes(),before)
            self.assertEqual(c['initial_checkpoint'],str(parent.resolve()))
            with self.assertRaises(ValueError):
                train(p/'i.npz',[3.],p/'wrong',mc,cfg,initial_checkpoint=parent)

if __name__=='__main__': unittest.main()
