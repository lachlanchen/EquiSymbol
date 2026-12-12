import cv2
import numpy as np
import pytest
from PIL import Image

from radial.stream_folio import Folio
from radial.stream_hand_page import (Interval,WIDTHS,GAP_FORMAT,Splitter,plane,runs,extent,observations)
from research.stream_hand_layout import layout,learn_examples
from research.train_stream_hand_page import choose
from research.stream_alphabets import sha


def specimen():
    page=np.full((130,180),255,dtype=np.uint8)
    page[10:50,10:24]=0
    page[10:50,30:40]=0
    page[24:35,79:134]=0
    page[88:120,33:59]=0
    return page


def test_disconnected_and_lossless():
    sp=Splitter(.25)
    shot=Image.fromarray(specimen())
    stream=sp(shot)
    assert [c.box for c in stream.cells]==[(10,10,40,50),(79,24,134,35),(33,88,59,120)]
    assert [c.line for c in stream.cells]==[0,0,1]
    assert sp(Image.fromarray(255-specimen())).cells[0].box==stream.cells[0].box
    assert stream.project()=='\ufffc'*3
    assert Folio.read(stream.framed()).fingerprint==stream.fingerprint
    for c in stream.cells:
        assert shot.crop(c.box).convert('RGBA').tobytes()==c.rgba
    assert len(sp(Image.new('L',(20,30),255)))==0
    assert len(sp(Image.new('RGBA',(20,30))))==0


def test_ragged_and_one():
    for x in ([],[0],[1],[1,1,0,1],[0,1,0,0,1,0]):
        raw=np.array([x],bool)
        p=observations(raw,2,False)
        assert p.groups(np.ones(len(p.distance),bool))==list(zip(*runs(x)))
        assert p.groups(np.zeros(len(p.distance),bool))==([(x.index(1),len(x)-x[::-1].index(1))] if 1 in x else [])


@pytest.mark.parametrize('mode',['compact','spaced'])
def test_alignment_and_valid_decisions(mode):
    src=[specimen()[:60,:55] for _ in range(32)]
    rng=np.random.default_rng(212)
    data=layout(rng,src,mode)
    assert sum(int(y.sum()) for x,y in learn_examples(data))==len(data.ink)-1
    assert data.align(data.ink)==list(range(len(src)))
    e=data.ink[0]
    assert data.align([Interval(e.box,7)],True)==[-1]
    assert data.align([Interval(e.box,7)])==[0]
    assert data.align([Interval((0,1,20,27),0)])==[-1]


def test_numpy_layer_and_pins(tmp_path):
    data=[np.zeros(WIDTHS[0]),np.ones(WIDTHS[0])]
    for i,j in zip(WIDTHS,WIDTHS[1:]):
        data.extend([np.zeros((i,j)),np.zeros(j)])
    file=tmp_path/'weights.npz'
    np.savez(file,schema=GAP_FORMAT,learned=True,cut=-.5,**{
         f'p{i}':t.astype(np.float32) for i,t in enumerate(data)})
    full=Splitter.load(file,expected=sha(file))
    mask=specimen()<128
    assert full.locate(mask)==Splitter(0).locate(mask)
    data[1][:]=0
    with pytest.raises(ValueError):
        Splitter(.1,data)
    with pytest.raises(ValueError):
        Splitter.load(file,expected='0'*64)
    assert choose([dict(accuracy=.7,extra=e,cut=t) for e,t in [(2,2),(0,1),(0,0)]])['cut']==1
