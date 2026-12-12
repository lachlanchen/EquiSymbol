import itertools
import random
from dataclasses import asdict

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from radial.ink_model import EquiSymbol, restore_language
from radial.stream_codec import START, END, FORM, READ, LIMIT, ASSISTANT, V
from radial.stream_decoding import Wire, Decoder, Emission, utf8_after
from radial.stream_dialogue import Turn, input_frame
from radial.stream_input import Input
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_pointer import AddressHead
from radial.stream_shelf import file_hash
from radial.stream_symbols import packet


@pytest.fixture(scope='module')
def camera():
    torch.set_num_threads(1)
    return Input.load()


def miniature():
    torch.manual_seed(33)
    c=LanguageConfig(depth=2,width=32,hidden=64,heads=4,kv=2,tail=8192,tail_rank=16,context=100)
    return StreamLM(c,torch.randperm(V)).eval()


def test_restore_one_asset(camera,tmp_path):
    net=miniature()
    address=AddressHead(32,8)
    path=tmp_path/'weights.safetensors'
    state={**net.state_dict(),**{'address.'+k:v for k,v in address.state_dict().items()}}
    save_file(state,str(path))
    with pytest.raises(ValueError):
        restore_language(path,asdict(net.cfg),'mismatched')
    ready=EquiSymbol.load(camera,path,asdict(net.cfg),sha256=file_hash(path))
    assert ready.address.rank==8
    with torch.no_grad():
        tokens=torch.randint(V,(2,17))
        assert torch.equal(ready.language(tokens),net(tokens))
    old=ready.decoder
    ready.eval()
    assert ready.decoder is not old
    ready.train()
    with pytest.raises(RuntimeError):
        ready.continue_text('x')


def test_utf8_boundaries(camera):
    table=Wire(camera.codec)
    for point in (0,100,127,128,300,2047,2048,3407,5631,0xd7ff,0xe000,0xffff,0x10000,0x10ffff):
        blob=chr(point).encode()
        for j in range(len(blob)+1):
            state=utf8_after(0,blob[:j])
            assert state>=0 and utf8_after(state,blob[j:])==0
    rng=random.Random(131)
    for _ in range(2000):
        s=rng.randbytes(rng.randrange(1,10))
        try:
            s.decode('utf-8')
            valid=True
        except UnicodeError:
            valid=False
        assert (utf8_after(0,s)==0)==valid
    for invalid in (b'\xf5',b'\xc1',b'\xe0\x9f',b'\xed\xa0',b'\xf4\x90',b'\xf0\x82'):
        assert utf8_after(0,invalid)==-1
    assert not table.legal(0,4,[],True,None)[READ]
    assert table.legal(0,5,[],True,None)[READ]
    single=lambda s:camera.codec.vocabulary.index(bytes([s]))
    assert not table.legal(0,1,[],False,None)[single(0xe1)]
    assert table.legal(0,3,[],False,None)[single(0xe1)]
    assert table.legal(0,3,[READ,8],True,None).nonzero().flatten().tolist()==[FORM]
    assert table.legal(0,1,[READ,8,FORM,9],True,2).nonzero().flatten().tolist()==[END]


@torch.inference_mode()
def test_compact_without_expanding_and_cached_prefixes(camera):
    net=miniature().double()
    test=torch.randint(0,LIMIT,(2,43))
    a=Decoder(net,camera.codec)
    b=Decoder(net,camera.codec,compact=True)
    assert b.keys is None
    torch.testing.assert_close(a.embed(test),b.embed(test),atol=1e-12,rtol=1e-12)
    expected=net(test)
    cache={}
    marks=[0,40,41,42,43]
    for i,j in zip(marks,marks[1:]):
        h=b.hidden(test[:,i:j],cache)
        ll=b.readout(h)
        torch.testing.assert_close(expected[:,i:j],ll,atol=1e-12,rtol=1e-12)
    assert a.generate([START,7,11],limit=10).ids==b.generate([START,7,11],limit=10).ids


@torch.inference_mode()
def test_model_stream_parity(camera):
    net=miniature()
    model=EquiSymbol(camera,net,address=AddressHead(32,8)).eval()
    original='苍山 over 水'
    stream=model.inspect(original)
    payloads=[original,stream,{'ids':list(stream.ids)},{'codepoints':[ord(c) for c in original]},packet(stream)]
    outs=[model(x,question='What?',limit=15,wire=True) for x in payloads]
    assert len({r.reply.ids for r in outs})==1
    assert outs[0].reply.valid_utf8
    assert all(r.generated==r.output.text and model.inspect(packet(r.output)).ids==r.output.ids for r in outs)
    first=outs[0].reply.trace[0]
    assert first.gate>0 and first.copy_share>=0 and first.address_share<=first.copy_share
    assert model.continue_text('hi',limit=3).reply.trace[0].gate==0
    with pytest.raises(ValueError):
        model('a'*1000)
    with pytest.raises(ValueError):
        model('x',history=[Turn('source','x')])
    with pytest.raises(ValueError):
        model.decoder.generate([START],[True])
    model.eval()
    blank=Image.new('L',(60,32),color=255)
    assert model(blank,limit=2).reply.ids==model('',limit=2).reply.ids


def test_request_envelope_and_missing_page(camera):
    class Conversation:
        step=0

        def generate(self,prefix,marks,**kwargs):
            self.step+=1
            if self.step==1:
                assert kwargs['requests'] is True
                seq=[READ,*camera.codec.encode('x'),FORM,*camera.codec.encode('entry'),END]
                return Emission('',tuple(seq),'eos',True,len(prefix),())
            ids,available=input_frame(camera.codec,[Turn('user','q'),Turn('lookup','x','entry'),Turn('source','∅')])
            assert prefix==ids and marks==available and kwargs['requests'] is False
            return Emission('',(END,),'eos',True,len(prefix),())

    model=EquiSymbol(camera,miniature()).eval()
    model._session=Conversation()
    result=model('q')
    assert result.lookup.head=='x' and not result.lookup.found and model._session.step==2
    assert result.output.ids==()
