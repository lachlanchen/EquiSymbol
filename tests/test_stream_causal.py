import pytest
import torch
import torch.nn.functional as F

from radial.stream_causal import Causal,ConsistentDecoder
from radial.stream_precision import PackedLM,Dot
from radial.stream_language import StreamLM,LanguageConfig


@pytest.fixture(scope='module')
def ops():
    return Causal()


def test_projection(ops):
    torch.manual_seed(73)
    w=torch.randn(55,82)
    for x,r in [(torch.randn(2,23,55),False),(torch.randn(2,23,82),True)]:
        y=ops.project(x,w,r)
        expected=x.double()@(w.T if r else w).double()
        torch.testing.assert_close(y.double(),expected,rtol=1e-5,atol=1e-5)
        assert torch.equal(y,torch.cat([ops.project(t,w,r) for t in x.split(1,1)],dim=1))
    with pytest.raises(ValueError): ops.project(x,w)
    with pytest.raises(ValueError): ops.project(x.double(),w,True)


@pytest.mark.parametrize('n,h,g,dim',[(1,3,1,8),(2,4,4,16),(64,10,5,64),(201,4,1,32)])
def test_causal(ops,n,h,g,dim):
    torch.manual_seed(n+552)
    q=torch.randn(2,h,dim,n).transpose(2,3)
    k=torch.randn(2,g,n,dim)
    if n>1: k[:,:,-1]=k[:,:,0]
    v=torch.randn_like(k)
    y=ops.attention(q,k,v)
    expected=F.scaled_dot_product_attention(q.double(),k.double(),v.double(),is_causal=True,enable_gqa=h!=g)
    torch.testing.assert_close(y.double(),expected,rtol=0,atol=2e-5)
    for j in {0,n//2,n-1}:
        assert torch.equal(y[:,:,j:j+1],ops.attention(q[:,:,j:j+1],k[:,:,:j+1],v[:,:,:j+1]))
        assert torch.equal(y[:,:,j:],ops.attention(q[:,:,j:],k,v))
    with pytest.raises(ValueError): ops.attention(q,k,v.double())
    with pytest.raises(ValueError): ops.attention(q[:,:,:,:-1],k,v)


def test_schedule(ops):
    torch.manual_seed(23)
    cfg=LanguageConfig(width=128,heads=4,kv=2,depth=3,hidden=256,tail=12288,tail_rank=64)
    net=StreamLM(cfg).eval().requires_grad_(False)
    dot=Dot()
    ids=torch.randint(0,16384,(2,129))
    for m in ('mixed','int8'):
        packed=PackedLM(cfg,m,dot,net)
        d=ConsistentDecoder(packed,None,causal=ops)
        z=d.readout(d.hidden(ids,{}))
        for cuts in ([103,21,5],[37,1,90,1]):
            state={}
            different=torch.cat([d.readout(d.hidden(part,state))
                    for part in ids.split(cuts,dim=1)],1)
            assert torch.equal(z,different)
