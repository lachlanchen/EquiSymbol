import copy
from pathlib import Path

import pytest
import torch
from PIL import Image

from radial.stream_actions import Alphabet,Spellings,Unmapped,mark
from radial.stream_codec import V,LIMIT,StreamCodec,USER,END
from radial.stream_decoding import Decoder
from radial.stream_field import FieldDecoder,walsh,mix
from radial.stream_folio import Folio,Glyph
from radial.stream_language import LanguageConfig,StreamLM
from radial.stream_raster import Tiles

@pytest.fixture(scope='module')
def bank():
    codec=StreamCodec.load(Path(__file__).resolve().parents[1]/'models/glyph-stream/bytes.json')
    return codec,Alphabet.native(Spellings(Tiles.load()),codec)


def test_byte_grouping_and_pixels_only(bank):
    codec,b=bank
    text='e\u0301語𒀭👁️\n\x00\u200d\U0010ffff'
    one=b.encode(text)
    two=tuple(b.lookup[bytes([x])] for x in text.encode())
    assert one!=two
    for seq in one,two:
        result=b.transcode(seq)
        assert result.destination==one and result.text==text
        recovered=Folio.read(result.tiles.framed())
        assert b.spelling.bytes(recovered).decode()==text
        assert result.final.fingerprint==Folio.typed(text,b.spelling.tiles).fingerprint
        prev=0
        for i,stop in zip(seq,result.ends,strict=True):
            assert b.address(recovered.take(range(prev,stop)))==i
            prev=stop
    assert b.transcode(()).text==''


def test_empty_crop_corruption_and_roles(bank):
    _,b=bank
    for i in range(LIMIT,V):
        glyph=Folio.read(b.action(i).framed())
        assert b.address(glyph,internal=True)==i
        with pytest.raises(Unmapped): b.address(glyph)
        with pytest.raises(Unmapped): b.transcode([i])
    real=b.action(13).cells[0]
    with pytest.raises(Unmapped): b.address(Folio(()))
    with pytest.raises(ValueError): b.action(True)
    fake=Glyph(32,32,real.rgba[:3]+b'\x00'+real.rgba[4:],text='a')
    with pytest.raises(Unmapped): b.address(Folio((fake,)))
    with pytest.raises(Unmapped): b.address(Folio((Glyph(16,64,real.rgba),)))
    with pytest.raises(Unmapped):
        b.address(Folio((Glyph.from_image(Image.fromarray(mark(65))),)))
    seq=tuple(b.lookup[bytes([x])] for x in '字'.encode())
    with pytest.raises(UnicodeError): b.transcode(seq[:1])


def test_overlong_subdivision(bank):
    _,b=bank
    # Some valid Unicode spellings are themselves one byte-level action.
    i=next(i for i,w in enumerate(b.words) if len(w)==2 and w[0] in range(194,224)
           and w[1] in range(128,192))
    fake=Folio(tuple(b.spelling.render(bytes([v])).cells[0] for v in b.words[i]))
    assert b.spelling.bytes(fake)==b.words[i]
    with pytest.raises(Unmapped): b.address(fake)


def test_field_feedback_and_intervention(bank):
    torch.manual_seed(1)
    codec,b=bank
    cfg=LanguageConfig(width=32,heads=4,kv=2,hidden=64,depth=2,tail=12288,tail_rank=16)
    net=StreamLM(cfg,permutation=torch.randperm(V)).double().requires_grad_(False).eval()
    direct=Decoder(net,codec,compact=True)
    seen=[]
    spec=FieldDecoder(copy.deepcopy(net),codec,b.spelling.tiles,
                         observe=lambda step,item:seen.append(item))
    ids=torch.tensor([[USER,0,34,12100,22,END]])
    torch.testing.assert_close(spec.embed(ids),direct.embed(ids),atol=1e-12,rtol=0)
    h=net.states(ids)
    desired=direct.readout(h)
    packed=desired.index_select(-1,net.dic.unpack.argsort())
    torch.testing.assert_close(spec.field(h),walsh(packed),atol=1e-12,rtol=0)
    torch.testing.assert_close(spec.readout(h),desired,atol=1e-12,rtol=0)
    torch.testing.assert_close(mix(mix(packed)),packed)
    assert spec.generate(ids[0].tolist(),limit=7).ids==direct.generate(ids[0].tolist(),limit=7).ids
    assert all(isinstance(g,Folio) for g in seen) and len(seen)>0
    # Only a replacement field is presented at the decision point.
    field=torch.zeros(1,V,dtype=torch.float64)
    field[0,net.dic.unpack[END]]=1
    spec.edit=lambda v:walsh(field)
    assert spec.generate(ids[0].tolist(),limit=3).stop=='eos'
    spec.edit=lambda v:v*float('nan')
    with pytest.raises(ValueError): spec.generate(ids[0].tolist(),limit=3)
    with pytest.raises(ValueError): FieldDecoder(spec.model,codec,b.spelling.tiles)
    with pytest.raises(ValueError): walsh(torch.zeros(7))
