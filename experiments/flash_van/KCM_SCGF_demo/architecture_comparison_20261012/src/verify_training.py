import copy,json,torch
from field_models import build
from bounded_training import bounded_backward,sample_complete
from neural_proposal import KCMRules,path_scores,boundary_term

torch.set_num_threads(1)
torch.manual_seed(1039)
records=[]
for arch in ('mlp','prefix'):
    net=build(arch,L=6,anchors=3).double()
    with torch.no_grad():
        net.out.weight.normal_(0.,.015)
    rules=KCMRules(6,'FA',.5,'cpu')
    path=sample_complete(net,rules,1,-.3,2.,8,'cpu')
    path={k:v.double() if v.is_floating_point() else v for k,v in path.items()}
    for objective in ('reverse','forward'):
        net.zero_grad(set_to_none=True)
        logq,integ=path_scores(net,rules,path,1,-.3)
        F=boundary_term(net,rules,path,1,-.3)-integ
        if objective=='reverse':
            loss=F.mean()+((F.detach()-F.detach().mean())*logq).mean()
        else:
            loss=-(torch.softmax(-F.detach(),0)*logq).sum()
        loss.backward()
        reference={k:p.grad.clone() for k,p in net.named_parameters()}
        net.zero_grad(set_to_none=True)
        result=bounded_backward(net,rules,path,1,-.3,objective,chunk=7)
        diffs=[float((p.grad-reference[k]).abs().max()) for k,p in net.named_parameters()]
        assert max(diffs)<1e-10,(arch,objective,max(diffs))
        assert torch.max(torch.abs(result['F']-F.detach()))<1e-10
        records.append(dict(architecture=arch,objective=objective,max_gradient_error=max(diffs)))
    if arch=='prefix':
        x=torch.zeros(4,6,dtype=torch.double);x[:,0]=1
        a=torch.tensor([0,1,0,0]);x[2,2]=1;x[3,5]=1
        y=net(x,a)
        assert (y[1:]-y[0]).abs().min()>1e-8
        records.append(dict(check='prefix_and_early_and_last_spin_affect_field',differences=(y[1:]-y[0]).detach().tolist()))
print(json.dumps(records,indent=2))
