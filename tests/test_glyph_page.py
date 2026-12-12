import numpy as np
import torch
from radial.glyph_layout import Bands
from radial.glyph_page import band_map,joined_text,page_regions
from radial.stream_vision import Row


def test_tiles_preserve_receptive_field():
    torch.manual_seed(28373)
    net=Bands().eval()
    a=np.random.default_rng(274).random((289,423),dtype=np.float32)
    full=band_map(net,a,core=512)
    pieces=band_map(net,a,core=128)
    assert full.shape==(3,145,212)
    np.testing.assert_allclose(pieces,full,atol=1e-5,rtol=1e-6)


def test_join_only_neighboring_horizontal_fragments():
    def row(word,x,y,w=100,d="horizontal"):
        return Row(word,(x,y,x+w,y+26),.9,(),.91,d)
    first=row("文:",8,7)
    assert joined_text([first,row("word",110,8)])=="文: word"
    assert joined_text([first,row("word",110,42)])=="文:\nword"
    assert joined_text([first,row("word",140,8)])=="文:\nword"
    assert joined_text([row("上",4,0),row("下",104,4)])=="上下"
    assert joined_text([row("甲",0,3,d="vertical"),row("乙",108,2)])=="甲\n乙"


def test_long_side_uses_actual_pixel_density(monkeypatch):
    seen=[]
    def record(model,field):
        seen.append(field.shape)
        return np.zeros((3,field.shape[0]//2,field.shape[1]//2),np.float32)
    monkeypatch.setattr("radial.glyph_page.band_map",record)
    page_regions(None,np.zeros((2317,1600),np.float32))
    page_regions(None,np.zeros((1600,46),np.float32))
    assert seen[0][1]>=1500 and seen[1]==(1600,46)
