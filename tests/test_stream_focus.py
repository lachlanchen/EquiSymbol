from types import SimpleNamespace
import hashlib

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from radial.stream_codec import StreamCodec
from radial.stream_focus import Locator,describe,select,starts,extract,STEP,N_FEATURES


@pytest.fixture(scope='module')
def codec():
    return StreamCodec.load('models/glyph-stream/bytes.json')


def test_first_last_unicode_budget(codec):
    raw='甲乙爱 🐢 專題 an ordinary stream 😀\n'*100
    stream=codec.project(raw)
    for pos in starts(len(stream.ids),80):
        x=extract(codec,stream,int(pos),80,'test')
        assert x.text==raw[x.start:x.stop]
        assert len(codec.encode(x.text))==x.tokens<=80
        if not pos:
            assert x.start==0
        if pos+80==len(stream.ids):
            assert x.stop==len(raw)
    with pytest.raises(ValueError):
        extract(codec,stream,-1,20,'test')


def test_posterior_against_dense():
    rng=np.random.default_rng(1328)
    for n in (1,2,63,64,65,123,640,888,2400,20997):
        for limit in (53,101,640):
            scores=rng.standard_normal((n+63)//64)
            per_token=np.exp(scores)[np.arange(n)//STEP]
            per_token[(len(scores)-1)*STEP:]*=STEP/((n-1)%STEP+1)
            per_token/=per_token.sum()
            a,p=select(scores,n,limit)
            expected=max(per_token[int(t):int(t)+limit].sum() for t in starts(n,limit))
            assert abs(p-expected)<1.e-12
            assert abs(per_token[a:a+limit].sum()-expected)<1.e-12


def test_named_overlap_and_noise(codec):
    passage='他坐在窗边看书。 '*320+' The journal discussed geochronology in Limburg. '+' 他起身离开。'*400
    stream=codec.project(passage)
    model=Locator().eval()
    for rule in ('overlap','idf'):
        out=model.locate(codec,stream,'Which journal discussed geochronology?',method=rule)
        assert 'geochronology' in out.text
        assert out.start<passage.index('journal')<out.stop
    for q in ('??','論文', '2024年?', 'คำ', 'X'):
        v=describe(stream,q)
        assert np.isfinite(v.features).all() and v.features.shape[1]==N_FEATURES
        assert model.locate(codec,stream,q).tokens<=640
    with pytest.raises(ValueError):
        model.locate(codec,stream,'')
    quick=codec.project('甲乙。')
    assert model.locate(codec,quick,'').text==quick.text


def test_stored_reader(tmp_path,codec):
    torch.manual_seed(77)
    model=Locator().eval()
    sample=codec.project('眼前的山是綠色的。 '*400)
    query='What is the colour?'
    out=model.locate(codec,sample,query)
    f=tmp_path/'net.safetensors'
    save_file(model.state_dict(),str(f))
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    assert Locator.load(f,sha).locate(codec,sample,query)==out
    with pytest.raises(ValueError):
        Locator.load(f,'0'*64)


def test_untrusted_size():
    sample=SimpleNamespace(ids=(0,),spans=((0,1),),text='x')
    with pytest.raises(ValueError):
        describe(sample,'A'*17000)
    with pytest.raises(ValueError):
        select(np.array([np.nan]),1,1)
