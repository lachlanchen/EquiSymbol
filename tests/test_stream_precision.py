import pytest
import torch

from radial.stream_language import StreamLM,LanguageConfig
from radial.stream_precision import Dot,Packed,PackedLM,PackedDecoder,quantize,packed,FRACTIONS
from radial.stream_shelf import file_hash

@pytest.fixture(scope='module')
def dot():
    return Dot()


def unpack(p):
    a=p.reshape(*p.shape[:-1],-1,32)
    return (torch.cat((a&15,a>>4),-1).int()-8).flatten(-2)


def test_rounding_and_bound():
    a,s=quantize(torch.tensor([[0.,0.,0.,0.],[.5,1.5,2.5,127.],[-.5,-1.5,-2.5,-127.]]))
    assert s.flatten().tolist()==[1,1,1]
    assert a.tolist()==[[0]*4,[0,2,2,127],[0,-2,-2,-127]]
    with pytest.raises(ValueError): packed(torch.zeros(5,96),8)
    with pytest.raises(ValueError): packed(torch.zeros(5,64,dtype=torch.double),8)
    with pytest.raises(ValueError): packed(torch.full((2,64),float('nan')),4)


def test_nibbles():
    torch.manual_seed(378)
    w=torch.randn(8,64)
    w[0].zero_()
    codes,scales=packed(w,4)
    assert codes.shape==(8,32) and scales.shape==(8,1)
    for row,(data,m,scale) in enumerate(zip(w,unpack(codes),scales)):
        def test_clip(c):
            s=max(abs(float(z)) for z in data)*c/7 or 1.
            small=[min(7,max(-7,round(float(x)/s))) for x in data]
            loss=sum((q*s-float(z))**2 for q,z in zip(small,data))
            return loss,s,small
        loss,s,small=min((test_clip(c) for c in FRACTIONS),key=lambda x:x[0])
        assert small==m.tolist() and float(scale)==pytest.approx(s)


@pytest.mark.parametrize('bits',[8,4])
def test_all_kernels_and_batches(dot,bits):
    torch.manual_seed(281)
    for n,k in ((1,64),(5,320),(4,640),(7,1728),(2,65536)):
        x=torch.randint(-127,128,(n,k)).float()
        w=torch.randint(-127,128,(9,k)).float()
        x[0].fill_(127)
        w[0].fill_(-127)
        w[1].fill_(127)
        w[2].zero_()
        if len(x)>1: x[1].fill_(-127)
        module=Packed(9,k,bits,dot,source=w)
        module.check()
        a,r=quantize(x.reshape(n,-1,64 if bits==4 else k))
        a=a.reshape(n,k)
        r=r.reshape(n,-1)
        q,s=module.q,module.scale
        arr=q if bits==8 else unpack(q)
        act=a.double()*r.repeat_interleave(k if bits==8 else 64,1)
        actual=act@(arr.double()*s.repeat_interleave(k if bits==8 else 64,1)).T
        ref=dot(a,r,q,s,bits,cpu=0)
        for cpu in range(1,dot.cpu+1):
            assert torch.equal(dot(a,r,q,s,bits,cpu=cpu),ref)
        assert torch.equal(ref,module(x))
        assert torch.isfinite(ref).all()
        torch.testing.assert_close(actual,ref.double(),atol=max(1,k*1e-3),rtol=1e-4)
        with pytest.raises(ValueError): dot(a,r,q,s,bits,cpu=dot.cpu+1)
        with pytest.raises(ValueError): dot(a,r,q,s[:-1],bits)
        with pytest.raises(ValueError): dot(a,r,q.view(1,-1),s,bits)
        with pytest.raises(ValueError): dot(a.int(),r,q,s,bits)
        with pytest.raises(ValueError): dot(a,r,q,s,6)
    assert dot.lib.stream_dot(0,8,1,1,224,None,None,None,None,None)!=0


@pytest.mark.parametrize('mode',['mixed','int8'])
def test_roundtrip(dot,mode,tmp_path):
    torch.manual_seed(882)
    c=LanguageConfig(width=128,hidden=192,heads=4,kv=2,depth=2,tail=12288,tail_rank=64)
    model=StreamLM(c).eval().requires_grad_(False)
    x=torch.randint(0,c.vocabulary,(2,20))
    plain=model(x)
    pack=PackedLM(c,mode,dot,model).check()
    file=tmp_path/'model.safetensors'
    pack.save(file)
    loaded=PackedLM.restore(file,file_hash(file),dot)
    assert sum(t.numel()*t.element_size() for t in loaded.state_dict().values())<.35*sum(
        t.numel()*t.element_size() for t in model.state_dict().values())
    result=loaded(x)
    assert torch.equal(pack(x),result) and (result-plain).abs().mean()<.02
    cache={}
    decoder=PackedDecoder(loaded,None)
    # Pre-fill and incremental cached projections should have the same winners.
    answers=[]
    for curr in x.split(1,dim=1):
        answers.append(decoder.readout(decoder.hidden(curr,cache)))
    assert torch.equal(torch.cat(answers,1).argmax(-1),result.argmax(-1))
    with pytest.raises(ValueError): PackedLM.restore(file,'0'*64,dot)
    loaded.layers[0].qkv.q[0,0]=-128
    with pytest.raises(ValueError): loaded.check()
