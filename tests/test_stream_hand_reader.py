import numpy as np
from PIL import Image
import torch
from radial.stream_atlas import Reader,StrokeEncoder
from radial.stream_folio import Folio,png
from radial.stream_hand_page import Splitter
from radial.stream_hand_reader import ReferencePage,Sheet


def picture(inverted=False):
    a=np.full((100,280),255,np.uint8)
    a[20:70,20:27]=0
    a[20:70,102:109]=0
    a[20:25,103:150]=0
    a[25:32,200:250]=0
    return Image.fromarray(255-a if inverted else a)


def test_product_includes_intermediate_ink():
    torch.manual_seed(55)
    sp=Splitter(.2)
    m=Reader(StrokeEncoder('small').eval(),threshold=.01)
    a=Sheet.read(picture(),sp)
    assert len(a.original)==3
    b=Sheet.read(a.original.framed(),sp)
    assert a.optical.fingerprint==b.optical.fingerprint
    r=ReferencePage(m,sp,picture())
    s=ReferencePage(m,sp,a.original.framed())
    for q in (picture(),picture(True),a,b.original,b.original.framed(),png(picture())):
        x=r(q)
        assert x.used==(0,1,2)
        assert x.surface.fingerprint==a.original.fingerprint
        assert x.surface.fingerprint==Folio.read(x.surface.framed()).fingerprint
        assert x.used==s(q).used
        assert x.receipt()['reference']==a.original.fingerprint
        assert len(x.words)>0


def test_rejection_preserves_query_color_and_alpha():
    torch.manual_seed(777)
    sp=Splitter(.2)
    m=Reader(StrokeEncoder('small').eval(),threshold=1.0009)
    r=ReferencePage(m,sp,picture())
    q=picture().convert('RGBA')
    q.putpixel((104,45),(17,44,57,203))
    result=r(q)
    assert result.used==(-1,)*3
    assert result.query.fingerprint==result.surface.fingerprint
    assert result.surface.cells[1].original().getpixel((2,25))==(17,44,57,203)
