from dataclasses import replace
from io import BytesIO

from PIL import Image
import numpy as np
import pytest

from radial.stream_folio import Glyph,Folio,NotFolio,png
from radial.stream_raster import Tiles


def arbitrary(seed):
    rng=np.random.default_rng(seed)
    w,h=rng.integers(1,81,size=2)
    return Glyph.from_image(Image.fromarray(rng.integers(256,size=(h,w,4),dtype='u1')))


def test_unknowns_remain_images():
    a,b=arbitrary(0),arbitrary(1)
    x=Folio((a,b,a))
    assert x.project()=='\ufffc'*3
    z=Folio.read(x.framed(2))
    assert z==x
    assert z.cells[0].digest!=z.cells[1].digest
    assert z.take([1,0,0,1]).cells==(b,a,a,b)
    assert z.canvas().size==(32*3,32)
    p=Image.open(BytesIO(x.framed()))
    assert p.info=={}
    assert Folio.read(png(p))==x
    assert all(np.array_equal(c.pixels(),np.array(c.original())) for c in x.cells)
    guessed=Folio((replace(a,suggested='山'),b,a))
    assert guessed.project()==x.project()
    assert guessed.project(suggestions=True)=='山\ufffc\ufffc'
    assert guessed.framed()==x.framed()
    assert guessed.canvas().tobytes()==x.canvas().tobytes()


def test_roundtrip_carries_no_transcript():
    t=Tiles.load()
    original=' \n你好,𒀭𓄿☁Ω'+' \0木'*16
    folio=Folio.typed(original,t)
    assert Folio.join(folio.pages(7,12),t).project()==original
    assert Folio.join(folio.pages(1,4)).strip_labels()==folio.strip_labels()
    x=Folio(folio.cells+(arbitrary(8),))
    assert Folio.read(x.framed(),t).project()==original+'\ufffc'
    assert len(Folio(()))==0
    assert not list(Folio(()).pages())
    with pytest.raises(ValueError):
        Folio(()).framed()


def test_balanced_copy():
    f=Folio(tuple(arbitrary(n) for n in range(9)))
    key,data=f.pointers([7,0,8,7])
    z=bytearray(data)
    z[:1023]=bytes(c^255 for c in z[:1023])
    z[1023]^=127
    reread,edits=f.dereference(key,z)
    assert edits==(8191,0,0,0)
    assert reread==f.take([7,0,8,7])
    with pytest.raises(ValueError):
        f.take([0,1]).dereference(key,data)
    z[1023]^=128
    with pytest.raises(ValueError):
        f.dereference(key,z)
    for bad in (-1,9,True):
        with pytest.raises(ValueError):
            f.pointers([bad])


def test_page_ruler_damage():
    a=Folio(tuple(arbitrary(i) for i in range(10)))
    img=np.asarray(Image.open(BytesIO(a.framed(3))))
    for y,x in [(0,0),(0,4),(4,6),(4,4),(-1,-1)]:
        altered=img.copy()
        altered[y,x]=0
        with pytest.raises(NotFolio):
            Folio.read(Image.fromarray(altered))
    with pytest.raises(NotFolio):
        Folio.read(Image.new('RGB',(32,32),'white'))
    for i in range(1,10):
        assert Folio.read(a.framed(i))==a
