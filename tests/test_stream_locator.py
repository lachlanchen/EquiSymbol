import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from radial.stream_locator import (Locator, Spot, suppress, order, route, detect,
                                   surface, RegionLayer, TILE, USE, MARGIN)
from radial.stream_folio import Folio


def test_nms():
    box = [(1,1,30,35),(2,4,25,37),(4,36,24,77),(100,5,140,55)]
    assert suppress(box,[.5,.9,.7,.9]) == [1,3,2]
    assert suppress(box,[.9,.9,.7,.9]) == [0,3,2]
    assert suppress([],[]) == []
    with pytest.raises(ValueError):
        suppress(box,[.6,.9,.5,float('nan')])


def test_lines():
    points = [Spot((15,31,17,49),.21),Spot((3,3,8,22),.23),Spot((2,26,11,46),.9),
              Spot((10,4,25,19),.22),Spot((38,56,59,78),.051)]
    kept = order(points,.2)
    assert [p.score for p in kept]==[.23,.22,.9,.21]
    assert [p.line for p in kept]==[0,0,1,1]
    assert route(kept,.2)
    assert not route(kept[:3],.2)
    assert not route(kept,.7)
    im=Image.fromarray(np.random.default_rng(8).integers(0,256,size=(62,32,4),dtype='u1'))
    f=surface(im,kept)
    assert f.project(suggestions=True)=='\ufffc'*4
    assert Folio.read(f.framed())==f.strip_labels()
    for g in f.cells:
        assert g.rgba==im.crop(g.box).tobytes()
        assert g.method=='centre'
    with pytest.raises(ValueError):
        surface(im,points)


class Grid(nn.Module):
    """Synthetic positive every 384 image pixels, with known edge geometry."""
    def __init__(self):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(()))
    def forward(self,x):
        if x.shape[2:]!=(TILE,TILE):
            raise AssertionError(x.shape)
        a=x.new_full((len(x),1,TILE//4,TILE//4),-50,dtype=torch.float32)
        c=(MARGIN+28)//4
        a[:,:,c,c] = 10
        return a,torch.full_like(a.expand(-1,4,-1,-1),10),torch.full_like(a,50)


def test_tiled(monkeypatch):
    monkeypatch.setattr('radial.stream_locator.resolutions',lambda *_: (1.,))
    im=Image.new('RGB',(USE*2+16,USE+60))
    m=Grid().eval()
    regions=detect(m,im,batch=3)
    assert regions==detect(m,im,batch=1)
    assert len(regions)==4
    assert [p.box for p in regions]==[(20,20,40,40),(20+USE,20,40+USE,40),
                                      (20,20+USE,40,40+USE),(20+USE,20+USE,40+USE,40+USE)]
    class Reader:
        def emit(self,text,source):
            return (text,source)
    got=RegionLayer(Reader(),m,.2)(im)
    got.verify()
    assert got.view==('\ufffc'*4,'impressions')
    assert len(got.folio.cells)==4
    assert RegionLayer(Reader(),m,.2)(im.crop((0,0,180,188))) is None


def test_shapes():
    net=Locator()
    im=torch.randint(0,256,(2,1,96,128),dtype=torch.uint8)
    c,d,q,h=net(im,latent=True)
    assert c.shape==q.shape==(2,1,24,32)
    assert d.shape==(2,4,24,32) and torch.all(d>0)
    assert h.shape==(2,64,24,32)
    (c.mean()+d.mean()+q.mean()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
    assert sum(t.numel() for t in net.parameters())<1_500_000
