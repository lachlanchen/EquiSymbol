from io import BytesIO

from PIL import Image
import numpy as np
import pytest

from radial.stream_actions import Spellings,Unmapped
from radial.stream_folio import Folio,Glyph
from radial.stream_raster import Tiles
from radial.stream_weave import weave,Bank


def setup():
    raw=np.random.default_rng(7)
    pages=Folio(tuple(Glyph.from_image(Image.fromarray(raw.integers(0,256,(h,21,4),dtype=np.uint8)),
                       suggested='a',confidence=.7) for h in (6,22,95)))
    return pages,Bank.empty().include(pages),Spellings(Tiles.load())


def test_no_unicode():
    tape,bank,spelling=setup()
    answer=weave('器 [G3] [G1-G2] [G3]𪛖\n',spelling,bank)
    assert [v.address for v in answer.inserted]==[2,0,1,2]
    assert answer.projection=='器 \ufffc \ufffc\ufffc \ufffc𪛖\n'
    assert answer.emitted.endswith('[G3]𪛖\n')
    assert answer.receipt()['cells']==len(answer.projection)
    assert Image.open(BytesIO(answer.render())).height==72
    output=Folio.join(answer.surface.pages())
    assert output==answer.surface.strip_labels()
    for item in answer.inserted:
        assert output.cells[item.position].rgba==tape.cells[item.address].rgba
    with pytest.raises(Unmapped): spelling.bytes(output)
    with pytest.raises(ValueError):
        tape.take([2,1,0]).dereference(answer.bank,answer.words)


def test_unbound_and_invalid():
    _,bank,spelling=setup()
    sample='[G4] [G2-G1] [G-1] [G1]'
    assert weave(sample,spelling).projection==sample
    got=weave(sample,spelling,bank)
    assert got.projection=='[G4] [G2-G1] [G-1] \ufffc'
    assert got.unbound==('[G4]','[G2-G1]')
    assert len(got.inserted)==1
    assert weave('',spelling).projection==''
