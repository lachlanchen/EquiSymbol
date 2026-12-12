import itertools

import torch
from radial.stream_pointer import combine, distribute, AddressHead


def test_added_modes_and_calibration():
    # The most probable single route is 0.30 to address 2. The duplicate
    # addresses for 1 contribute 0.35 before generator mass is included.
    tokens=torch.tensor([[1,1,2,3]])
    logits=torch.tensor([[.20,.16,.06,.58]],dtype=torch.double).log()
    g=torch.logit(torch.tensor([.65],dtype=torch.double))
    s=torch.tensor([[.20,.15,.30,.001]],dtype=torch.double).log()
    p=distribute(logits,g,s,tokens,tokens.ne(3))
    expected=torch.tensor([[.07,.35+.35*.16,.30+.35*.06,.35*.58]],dtype=torch.double)
    torch.testing.assert_close(p.probability,expected)
    assert p.probability.argmax().item()==1 and abs(p.probability.sum().item()-1)<1e-12
    share,j,best=p.contributions(tokens,torch.tensor([1]))
    assert j.item()==0 and abs(share.item()-.35/expected[0,1])<1e-12
    assert abs(best.item()-.20/expected[0,1])<1e-12
    # Sum over every compatible history, feeding only the emitted surface.
    masses=[[.16*.35,.20,.15],[.06*.35,.30],[.20*.35]]
    paths=sum(a*b*c for a,b,c in itertools.product(*masses))
    assert abs(p.probability[0,[1,2,0]].prod().item()-paths)<1e-12


def test_empty_memory():
    q=torch.randn(2,7,requires_grad=True,dtype=torch.double)
    s=torch.randn(2,4,requires_grad=True,dtype=torch.double)
    g=torch.randn(2,requires_grad=True,dtype=torch.double)
    t=torch.tensor([[1,2,3,1],[5,6,1,1]])
    p=distribute(q,g,s,t,t<0)
    torch.testing.assert_close(p.probability,q.softmax(-1))
    loss=combine(-q.log_softmax(-1)[:,0],g,s,t<0,t==0)
    loss.sum().backward()
    assert (g.grad==0).all() and (s.grad==0).all()
    assert q.grad.isfinite().all()


def test_every_causal_prefix_and_marginal_gradient():
    torch.manual_seed(1)
    head=AddressHead(20,6).double()
    h=torch.randn(3,7,20,requires_grad=True,dtype=torch.double)
    token=torch.randint(0,4,(3,7))
    allowed=torch.rand(3,7)<.4
    allowed[0]=False
    allowed[2,:2]=True
    q=torch.randn(3,7,6,requires_grad=True,dtype=torch.double)
    y=torch.randint(0,6,(3,7))
    y[2,1:3]=token[2,:2]
    joint,gen=head.reference(h,q,y,token,allowed)
    path=[]
    for j in range(7):
        d=head.step(h[:,j],head.key(h[:,:j+1]),q[:,j],token[:,:j+1],allowed[:,:j+1])
        path.append(-d.probability.gather(1,y[:,j:j+1]).log())
    other=torch.cat(path,1)
    torch.testing.assert_close(joint,other)
    assert torch.equal(gen[0],joint[0])
    args=[h,q,*head.parameters()]
    for a,b in zip(torch.autograd.grad(joint.sum(),args,retain_graph=True),
                   torch.autograd.grad(other.sum(),args)):
        torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-12)


def test_missing_copy_does_not_underflow():
    nll=torch.tensor([4000.,4000.])
    gate=torch.tensor([1000.,1000.])
    s=torch.tensor([[1.,-1.],[1.,-1.]])
    allow=torch.tensor([[1,1],[1,1]],dtype=torch.bool)
    match=torch.tensor([[0,1],[0,0]],dtype=torch.bool)
    r=combine(nll,gate,s,allow,match)
    torch.testing.assert_close(r,torch.tensor([2.126928,5000.]))
