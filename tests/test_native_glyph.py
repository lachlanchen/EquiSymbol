import math

import numpy as np
import torch
from PIL import Image

from radial.native_glyph import Config, NativeGlyphLM, image_tensor
from research.native_glyph_data import BATCH, WINDOW, TEXT_SLOTS, Sources


def small():
    torch.manual_seed(123)
    return NativeGlyphLM(Config(width=32,layers=1,heads=4,rank=8))


def test_uniform_neutral_and_group_conditionals():
    model=small()
    h=torch.zeros((2,32))
    distribution=model.distribution(h)
    torch.testing.assert_close(distribution,torch.full_like(distribution,-math.log(6400)))
    h=torch.randn((2,32))
    groups=torch.tensor([5,99])
    want=model.distribution(h).reshape(2,100,64)[torch.arange(2),groups]
    got=model.root(h).log_softmax(-1)[torch.arange(2),groups,None]+model.conditional(h,groups).log_softmax(-1)
    torch.testing.assert_close(got,want)
    torch.testing.assert_close(model.distribution(h).logsumexp(-1),torch.zeros(2),atol=1e-6,rtol=0)


def test_causal_text_and_visual_gradient():
    model=small()
    ids=torch.tensor([[3,4,5]])
    picture=image_tensor(Image.new("L",(25,12),0))[None]
    first=model.hidden(ids,picture)
    second=model.hidden(torch.tensor([[3,4,9]]),picture)
    torch.testing.assert_close(first[:,:2],second[:,:2])
    assert not torch.equal(first,model.hidden(ids,torch.zeros_like(picture)))
    model.alphabet[4]=160
    nll,aux=model.loss(ids,torch.tensor([[4,5,-100]]),picture)
    (nll+aux).backward()
    for p in (model.patch.weight,model.root.weight,model.address,model.ink_head.weight,model.glyph.weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0


def test_permuted_pretraining_stream_covers_blocks():
    source=object.__new__(Sources)
    source.blocks=BATCH*len(TEXT_SLOTS)
    source.stride=17
    source.text=np.arange(source.blocks*WINDOW+1,dtype=np.int32)
    starts=[]
    for slot in TEXT_SLOTS:
        x,y,picture=source.lm(slot+1)
        assert picture is None
        torch.testing.assert_close(x+1,y)
        starts.extend((x[:,0]//WINDOW).tolist())
    assert sorted(starts)==list(range(source.blocks))


def test_native_incremental_decoder_matches_full_windows():
    from radial.native_decode import generate_cached
    from radial.native_glyph import codec
    tok=codec()
    model=NativeGlyphLM(Config(width=32,layers=2,heads=4,rank=8,context=16)).eval()
    for picture in (None,Image.new("L",(70,50),80)):
        for question in ("Hi","A long prompt "*12):
            turns=[("user",question)]
            old,original=model.reply(tok,turns,picture,10)
            new,ink=generate_cached(model,tok,turns,picture,10)
            assert all(old[k]==new[k] for k in ("ids","text","stop"))
            np.testing.assert_allclose(np.asarray(ink),np.asarray(original),atol=1)
            assert all(r["group"]*64+r["slot"]==i for r,i in zip(new["symbols"],new["ids"],strict=True))
