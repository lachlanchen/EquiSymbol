import numpy as np
import pytest
import torch
from torch.nn import functional as F

from radial.stream_language import StreamLM,LanguageConfig
from radial.stream_slim import CausalMoments,indices,narrow,solve


def tiny():
    torch.manual_seed(33016)
    model=StreamLM(LanguageConfig(width=32,heads=4,kv=2,hidden=48,depth=3,
                   context=48,vocabulary=256,tail=128,tail_rank=16),torch.randperm(256))
    return model.requires_grad_(False).eval()


def test_independent_augmented_least_squares():
    g=torch.Generator().manual_seed(71029)
    a=torch.randn(14,20,generator=g,dtype=torch.float64)
    a[:,13:17]=a[:,:4]
    w=torch.randn(8,20,generator=g,dtype=torch.float64)
    h=a.T@a
    k,d=indices(h,w,16)
    c,r=solve(h,w,k,d)
    gram=np.vstack([a[:,k].numpy(),np.eye(len(k))*np.sqrt(r['regularizer'])])
    response=np.vstack([(a[:,d]@w[:,d].T).numpy(),np.zeros((16,8))])
    fitted=np.linalg.lstsq(gram,response,rcond=None)[0]
    np.testing.assert_allclose(fitted,c.T.numpy(),atol=1e-12)
    assert np.square(gram@fitted-response).sum()==pytest.approx(r['compensated_objective'])
    assert r['compensated_objective']<r['deleted_energy']


def test_copy_and_projection():
    model=tiny()
    x=torch.randint(256,(4,20))
    with CausalMoments(model) as m:
        full=model(x)
    assert m.observed==[80]*3
    grown,_=narrow(model,m.gram,48,'ridge')
    assert torch.equal(grown(x),full)
    a,log_a=narrow(model,m.gram,24,'delete')
    b,log_b=narrow(model,m.gram,24,'ridge')
    assert all(i['retained']==j['retained'] for i,j in zip(log_a,log_b))
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in b.parameters())==3*24*32*3
    assert torch.equal(model(x),full)
    cache={}
    steps=torch.cat([b(x[:,i:i+1],cache=cache) for i in range(20)],1)
    torch.testing.assert_close(steps,b(x),rtol=.0001,atol=.00001)
    layer=model.layers[0]
    h=torch.randn(7,32)
    first,second=layer.gate_and_value(h).chunk(2,-1)
    idx,_=indices(m.gram[0],layer.down.weight,24)
    z=(F.silu(first)*second)[:,idx]
    u,v=a.layers[0].gate_and_value(h).chunk(2,-1)
    torch.testing.assert_close(z,F.silu(u)*v)
    assert m.observed==[80]*3


def test_tie_and_empty_gram():
    k,d=indices(torch.eye(10),torch.ones(5,10),7)
    assert k.tolist()==list(range(7)) and d.tolist()==[7,8,9]
    with pytest.raises(ValueError):
        indices(torch.zeros(10,10),torch.ones(5,10),3)
    with pytest.raises(ValueError):
        indices(torch.eye(10),torch.ones(5,10),11)
