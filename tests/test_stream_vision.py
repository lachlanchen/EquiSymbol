from io import BytesIO
import pytest
import numpy as np
import torch
from PIL import Image
from radial.stream_codec import StreamCodec,END
from radial.stream_vision import StreamVision,image_from,line_record,Bands,GlyphLine,Region
from radial.glyph_line import LineConfig


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return StreamVision(Bands(),GlyphLine(LineConfig(groups=2,size=3)),"字abCD好",
                        StreamCodec.load("models/glyph-stream/bytes.json")).eval()


def test_text_symbol_injection(model):
    s="生僻字𠮷 and text."
    stream=model(s)
    assert model(stream) is stream
    p=stream.payload()
    assert model({"ids":p["ids"]}).text==s
    assert model({"codepoints":p["codepoints"]}).ids==stream.ids
    for bad in ({"ids":[END]},{"ids":[-1]},{"codepoints":[0xdada]},{"codepoints":[0x110000]},
                {"ids":[],"codepoints":[]},{"prompt":s}):
        with pytest.raises(ValueError):
            model(bad)


def test_alpha_blank_empty(model):
    img=Image.new("RGBA",(508,100),(1,2,3,0))
    data=BytesIO()
    img.save(data,format="PNG")
    for obj in (data.getvalue(),img,np.asarray(img)):
        assert model(obj).text==""
        assert model(obj).ids==()
    with pytest.raises(ValueError):
        model(Image.new("L",(5,1)))


def test_approximate_frame_coordinates():
    patch=Region(np.zeros((32,100)),10,10,110,42)
    r=line_record(patch,dict(text="AB",events=[[2,0,2,0.],[3,24,25,-1]],width=100))
    assert r.positions[0]==(10.,18.,1.)
    assert r.positions[1][:2]==(106.,110.)
    assert abs(r.confidence-.606531)<1e-6
