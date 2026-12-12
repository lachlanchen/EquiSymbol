from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from radial.stream_capture import (boundaries,cut,line_boxes,physical,CaptureLayer,upright)
from radial.stream_folio import Folio,Glyph
from radial.stream_raster import Tiles
from radial.stream_vision import Row,Stream
from radial.glyph_orientation import Orientation

@pytest.fixture(scope='module')
def tiles():
    return Tiles.load()


def view(rows,orient=Orientation()):
    return Stream('\n'.join(r.text for r in rows),(),(),rows,'image','',orient)


def test_centres_and_ink():
    profile=np.full(28,10.)
    profile[8:10]=0
    assert boundaries(28,[4,19])==[0,12,28]
    a,b,c=boundaries(28,[4,19],profile)
    assert (a,c)==(0,28) and 8<=b<=10
    assert boundaries(4,[0,0,0,0])==list(range(5))
    with pytest.raises(ValueError): boundaries(3,[1,2,3,4])
    with pytest.raises(ValueError): boundaries(5,[3,1])


def test_rectified_cut_is_lossless_and_preserves_suggestions(tiles):
    source=Image.fromarray(np.random.default_rng(91086).integers(0,256,(42,50,4),dtype='u1'))
    a=Row('xx',(-3,-4,35,11),.3,((0,6,.2),(20,24,.4)),.9)
    b=Row('日山',(30,6,51,44),.9,((10,16,1.),(26,29,.99)),.99,'vertical')
    for rule in ('midpoint','ink'):
        cap=cut(source,view([a,b]),tiles,rule=rule)
        cap.verify()
        assert cap.folio.project(suggestions=True)=='xx\n日山'
        assert cap.folio.project()=='\ufffc\ufffc\n\ufffc\ufffc'
        first,second,layout,c,d=cap.folio.cells
        assert first.box[2]==second.box[0] and first.box[:2]==(0,0)
        assert c.box[3]==d.box[1] and d.box[2:]==(50,42)
        assert first.digest!=second.digest and layout.text=='\n'
        assert cap.missing().getpixel((2,2))[3]==0
        assert cap.missing().getpixel((24,38))==source.getpixel((24,38))
        restored=Folio.join(cap.folio.pages())
        assert restored.fingerprint==cap.folio.fingerprint
    turns=upright(source,view([],Orientation(turns=1)))
    assert np.array_equal(np.asarray(turns),np.rot90(np.asarray(source),-1))


def test_no_transcript_does_not_discard_ink(tiles):
    data=np.full((68,52),255,np.uint8)
    data[11:39,8:20]=24
    cap=cut(Image.fromarray(data),view([]),tiles)
    assert cap.folio.cells[0].box==(8,11,20,39) and cap.fraction==1.
    assert cap.folio.cells[0].text is None
    assert not len(cut(Image.new('L',(81,91),255),view([]),tiles).folio)


def test_frame_rechecks_labels(tiles):
    cell=Glyph.from_image(Image.fromarray(tiles.tile('见')),text='水')
    arbitrary=Glyph.from_image(Image.new('RGB',(9,11),'red'),text='水')
    reader=SimpleNamespace(emit=lambda s,source:s)
    capture=CaptureLayer(SimpleNamespace(tiles=tiles,camera=SimpleNamespace(reader=reader)))
    item=Folio((cell,arbitrary))
    for x in (item,item.framed()):
        current=capture(x)
        assert current.view=='见\ufffc'
        assert current.folio.fingerprint==item.fingerprint


def test_degenerate_positions(tiles):
    row=Row('abc',(5,2,6,10),.45,((5,6,.1),)*3,.33)
    assert line_boxes(row,(32,32)) is None
    cap=cut(Image.new('L',(32,32),255),view([row]),tiles)
    assert cap.folio.cells[0].method=='region'
