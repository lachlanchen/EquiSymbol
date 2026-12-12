from io import BytesIO
import json
import numpy as np
import pytest
from PIL import Image

from radial.stream_raster import Tiles,escape,unescape,NotASheet,pack,unpack


@pytest.fixture
def font():
    a=np.full((32,32),255,dtype=np.uint8)
    a[15,:]=0
    return Tiles('甲',pack(a).tobytes())


def test_visible_only(font):
    text='甲Z \tx\n \n 𠀋 😀\u00a0'
    obj=font.render(text,columns=5)
    assert obj.rows==3 and obj.columns==5
    with Image.open(BytesIO(obj.png)) as im:
        assert not im.info and im.mode=='L'
        assert font.read(im.convert('RGB'))==text
        assert font.read(im.convert('RGBA'))==text
        pixels=np.array(im)
    pixels[0:32,0:32]=font.tile('問')
    changed=Image.fromarray(pixels)
    assert font.read(changed)=='問'+text[1:]
    pixels[0,12]^=1
    with pytest.raises(NotASheet):
        font.read(Image.fromarray(pixels))


def test_noncanonical(font):
    assert font.read(font.render('').png)==''
    with pytest.raises(NotASheet):
        font.read(font.render('   ').png,explicit=False)
    assert font.read(font.render('\n').png,explicit=True)=='\n'
    x=Image.open(BytesIO(font.render('').png))
    pad=np.asarray(x)
    with pytest.raises(NotASheet):
        font.read(Image.fromarray(np.hstack((pad,font.tile('甲')))))
    with pytest.raises(NotASheet):
        font.read(Image.fromarray(escape('甲')))
    alien=font.tile('甲').copy()
    alien[1,1]=85
    with pytest.raises(ValueError):
        Tiles('甲',pack(alien).tobytes())
    m=pack(font.tile('甲')).tobytes()
    with pytest.raises(ValueError):
        Tiles('甲乙',m+m)


def test_unicode():
    for i in (0,1,9,10,13,0x0123,0xabcd,0xd7ff,0xe000,0xfeff,0xfffd,0x10000,0x10ffff):
        assert unescape(escape(chr(i)))==chr(i)
    with pytest.raises(ValueError):
        escape(chr(0xd800))
    x=escape('x')
    x[0,0]=0
    with pytest.raises(NotASheet):
        unescape(x)
    assert len({escape(chr(16**i*j)).tobytes() for i in range(5) for j in range(1,16)})==75


def test_dimensions(font):
    rng=np.random.default_rng(44332)
    cells=rng.integers(0,4,(15,32,32),dtype='u1')*85
    np.testing.assert_array_equal(unpack(pack(cells)),cells)
    for value in [0,257,1.2,True]:
        with pytest.raises(ValueError):
            font.render('甲',columns=value)
    with pytest.raises(ValueError):
        font.render('A'*16385,columns=128)
    with pytest.raises(NotASheet):
        font.read(Image.new('L',(120,122),255))
    with pytest.raises(NotASheet):
        font.read(Image.new('RGBA',(32,32),(255,255,255,0)))
