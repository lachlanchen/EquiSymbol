import base64
import io

import numpy as np
from PIL import Image,ImageDraw,ImageFont
import pytest
import torch

from radial.stream_symbols import CAP,BYTES,V,SIZE,encode,decode,correlate,codewords,packet
from radial.stream_input import Input
from radial.stream_codec import END,START


@pytest.fixture(scope='module')
def eye():
    torch.set_num_threads(1)
    return Input.load()


def test_chip_distance_and_sign_balance():
    ids=[0,1,294,4813,END,START,V-1]
    a=codewords(ids)
    assert np.all(a.sum(1)==V)
    assert np.array_equal(a[:,::2],1-a[:,1::2])
    scores=correlate(a)
    assert np.all(scores[np.arange(len(ids)),ids]==SIZE)
    assert np.count_nonzero(scores)==len(ids)
    for i,x in enumerate(ids):
        for j,y in enumerate(ids):
            assert int(np.count_nonzero(a[i]!=a[j]))==(0 if x==y else V)


def test_all_distortions_inside_decoding_radius():
    rng=np.random.default_rng(16384)
    seq=[0,14,104,1603,4167,13191,16367]
    x=codewords(seq)
    budget=[0,1,12,44,340,2048,V//2-1]
    for i,d in enumerate(budget):
        x[i,rng.permutation(SIZE)[:d]]^=1
    answer=decode(np.packbits(x).tobytes())
    assert list(answer.ids)==seq and list(answer.changes)==budget
    w=codewords([491,623])
    mismatch=np.where(w[0]!=w[1])[0]
    w[0,mismatch[:V//2]]^=1
    with pytest.raises(ValueError):
        decode(np.packbits(w[0]).tobytes())


def test_vocabulary_boundaries(eye):
    for ids in ([END],[V],[-1],[True],[1]*(CAP+1)):
        with pytest.raises(ValueError):
            encode(ids)
    assert encode([])==b'' and decode(b'').ids==()
    with pytest.raises(ValueError):
        decode(b'\x00'*(BYTES-1))
    with pytest.raises(ValueError):
        decode(np.packbits(codewords([START])).tobytes())
    src=packet(eye('示'))
    for patch in ({'format':'unknown'},{'alphabet':'x'},{'words':'~'},{'ids':[0]}):
        with pytest.raises(ValueError):
            eye({**src,**patch})


def test_one_layer_and_manual_injection(eye):
    text='语言的演变 • photographs 𠀀 🌱'
    x=eye(text)
    assert eye(x) is x
    assert eye({'ids':list(x.ids),'alphabet':x.alphabet}).text==text
    assert eye({'codepoints':list(map(ord,text))}).ids==x.ids
    sig=packet(x)
    raw=bytearray(base64.b64decode(sig['words']))
    raw[0]^=0x91
    sig['words']=base64.b64encode(raw).decode()
    y=eye(sig)
    assert y.changes[0]==3 and y.text==text and y.ids==x.ids
    assert eye.output(y.ids).text==text
    x2=eye({'codepoints':list(map(ord,'符'+text[1:]))})
    assert x2.ids!=x.ids and x2.text.startswith('符')


def test_photographed_digits_are_read_without_boxes(eye):
    image=Image.new('L',(290,86),239)
    ImageDraw.Draw(image).text((17,14),'41907',font=ImageFont.truetype('DejaVuSerif.ttf',40),fill=19)
    b=io.BytesIO()
    image.save(b,format='PNG')
    pixels=eye(b.getvalue())
    assert pixels.text=='41907'
    assert pixels.ids==eye('41907').ids
    assert eye(packet(pixels)).ids==pixels.ids
    assert len(pixels.rows)==1
