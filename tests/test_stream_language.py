import pytest
import torch
from torch.nn import functional as F
from radial.stream_language import LanguageConfig,StreamLM,frequencies,rotate


@pytest.mark.parametrize("tail,rank,repeat",[(0,0,0),(80,16,0),(0,0,2),(80,16,2)])
def test_cache_assignment_and_control(tail,rank,repeat):
    torch.set_num_threads(1)
    torch.manual_seed(70)
    cfg=LanguageConfig(width=48,heads=6,kv=2,hidden=80,depth=6,vocabulary=128,
                       context=16,tail=tail,tail_rank=rank,repeat=repeat)
    lm=StreamLM(cfg,torch.randperm(128)).double()
    assert len(lm.route)==6 and len(set(lm.route))==6-repeat
    data=torch.randint(128,(2,12))
    scores=lm(data)
    cache={}
    first=lm(data[:,:5],cache=cache)
    assert first.shape==(2,5,128)
    assert torch.allclose(first,scores[:,:5],atol=1.e-9)
    for i in range(5,12):
        x=lm(data[:,i:i+1],cache=cache,last=True)
        assert torch.allclose(x[:,0],scores[:,i],atol=1.e-9)
    assert len(cache)==cfg.depth
    cost=lm(data[:,:-1],data[:,1:])
    assert torch.allclose(cost,F.cross_entropy(scores[:,:-1].flatten(0,1).float(),data[:,1:].flatten()))
    cost.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in lm.parameters())
    # Each address has equal probability at the neutral hidden state.
    zero=torch.zeros(1,48,dtype=torch.float64)
    assert (F.linear(zero,lm.dic()).softmax(-1)==1/128).all()


def test_rotations_preserve_norms():
    x=torch.randn(4,11,12,32)
    cs=frequencies(32,11,10000.)
    assert torch.allclose(rotate(x,cs).norm(dim=-1),x.norm(dim=-1),atol=1e-5)
