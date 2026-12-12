import numpy as np
from PIL import Image
import torch
from radial.glyph_layout import Bands, locate, recover, order_by_columns
from radial.glyph_pixels import Region, ink_field, whole_line, stripe


def test_columns_sorted_then_rows():
    def r(x,y):
        return Region(np.ones((10,40),np.float32),x,y,x+40,y+10)
    a,b,c,d=r(0,0),r(0,20),r(80,0),r(80,20)
    assert order_by_columns([d,b,c,a]) == [a,b,c,d]


def test_line_geometry_from_voted_distances():
    ink=np.zeros((72,160),np.float32)
    maps=np.zeros((3,36,80),np.float32)
    for center in (20,50):
        ink[center-7:center+7,14:138]=1
        for i in range(-2,2):
            maps[0,center//2+i,7:69]=.96
            maps[1,center//2+i,7:69]=8+2*i+1
            maps[2,center//2+i,7:69]=8-2*i-1
    regions=recover(ink,maps,1.)
    assert len(regions)==2
    for r,y in zip(regions,(20,50)):
        assert abs((r.top+r.bottom)/2-y)<1e-4
        assert r.ink.max()==1 and stripe(r).shape[0]==32
        assert abs(r.ink.sum()-14*124)<1


def test_canvas_white_and_polarity():
    torch.set_num_threads(1)
    net=Bands().eval()
    assert locate(net,ink_field(Image.new("L",(128,64),255)))==[]
    a=np.zeros((40,120),np.uint8)
    a[9:23,10:70]=255
    for image in (a,255-a):
        r=whole_line(ink_field(Image.fromarray(image)))
        assert r.ink.sum()==14*60
    net.train()
    y=net(torch.randn(2,1,128,256))
    target=torch.zeros_like(y)
    target[:,0,13:16]=1.
    net.loss(y,target).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
