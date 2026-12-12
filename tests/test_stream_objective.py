import numpy as np
import pytest
import torch
from radial.stream_codec import V,START,USER,ASSISTANT,END
from radial.stream_dialogue import ADDRESS as A,SUPERVISE as S
from radial.stream_language import LanguageConfig,StreamLM
from radial.stream_pointer import AddressHead
from research.stream_objective import packed_hidden,blocked_similarity,costs,separate,weighted
from research.stream_packs import Material,pack


def fixture():
    c=LanguageConfig(depth=3,width=32,heads=4,kv=2,hidden=64,context=196,tail=12288,tail_rank=16)
    torch.manual_seed(815)
    net=StreamLM(c,torch.randperm(V)).double()
    head=AddressHead(32,8).double()
    # A long request, an answer with a duplicate symbol, and the same
    # text without evidence. Include a target only in an earlier episode.
    rows=[
        [START,USER,4|A,4|A,5|A,END,ASSISTANT,4|S,8|S,END|S],
        [START,USER,6|A,END,ASSISTANT,4|S,END|S],
        [START,USER,7|A,*[19|A]*176,END,ASSISTANT,7|S,19|S,4|S,END|S],
        [123,*[k|S for k in (2,8,9,4,7,2,1)]],
        [START,USER,11|A,END,ASSISTANT,11|S,END|S]]
    sizes=np.array(list(map(len,rows)),np.int64)
    loss=np.array([sum(int(bool(k&S)) for k in r) for r in rows],np.int64)
    m=Material(np.array(sum(rows,[]),np.uint16),np.r_[0,sizes.cumsum()[:-1]],sizes-1,loss)
    b=pack(np.arange(len(rows)),m,'cpu',width=256,context=c.context)
    return net,head,b


def check_end_to_end(pointer):
    torch.set_num_threads(1)
    net,head,b=fixture()
    addr=head if pointer else None
    x,y=costs(net,addr,b)
    u,v,h=separate(net,addr,b)
    torch.testing.assert_close(x,u,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(y,v,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(packed_hidden(net,b,net.dic()),h,atol=1e-11,rtol=1e-11)
    params=[*net.parameters(),*(addr.parameters() if pointer else [])]
    derivative=lambda l,r:torch.autograd.grad(weighted(l,r,b.weight,b.weight.sum(),pointer),params)
    error=0.
    for i,j in zip(derivative(x,y),derivative(u,v),strict=True):
        torch.testing.assert_close(i,j,atol=1e-8,rtol=0)
        error=max(error,(i-j).abs().max().item())
    a,c=map(int,b.cumulative[3:5])
    assert torch.equal(x[a:c],y[a:c])
    return dict(parameters=len(params),loss_error=float((x-u).abs().max().detach()),grad_error=error)


@pytest.mark.parametrize('pointer',[True,False])
def test_isolated_gradients(pointer):
    check_end_to_end(pointer)


@torch.inference_mode()
def test_changing_previous_episode_or_future():
    torch.set_num_threads(1)
    net,head,b=fixture()
    prev=int(b.cumulative[1])
    where=int(b.cumulative[3])-10
    x=costs(net,head,b)
    b.ids[2:5]=torch.tensor([3,8,1],dtype=torch.int32)
    y=costs(net,head,b)
    assert all(torch.equal(u[prev:],v[prev:]) for u,v in zip(x,y))
    assert not torch.equal(x[0][:prev],y[0][:prev])
    b.ids[where]=123
    z=costs(net,head,b)
    assert all(torch.equal(u[:where],v[:where]) for u,v in zip(y,z))


def test_causal_block_coordinates():
    torch.manual_seed(33)
    n,d,head,block=1024,257,16,64
    q=torch.randn(n,head,dtype=torch.double,requires_grad=True)
    k=torch.randn_like(q,requires_grad=True)
    a=blocked_similarity(q,k,d,block)
    b=q@k.t()
    i=torch.arange(n)
    j=torch.arange(d+block)
    visible=i[:,None]//block*block-d+j[None]
    use=(visible>=0)
    corrected=b[i[:,None],visible.clamp_min(0)]*use
    torch.testing.assert_close(a,corrected)
    for x,y in zip(torch.autograd.grad(a.square().sum(),(q,k)),
                   torch.autograd.grad(corrected.square().sum(),(q,k))):
        torch.testing.assert_close(x,y)
