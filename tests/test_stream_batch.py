from pathlib import Path
import torch
import pytest

from radial.stream_batch import Parallel,Prompt,pack
from radial.stream_language import StreamLM,LanguageConfig
from radial.stream_dialogue import input_frame,Turn
from radial.stream_codec import StreamCodec,END,READ,FORM,START
from radial.stream_pointer import AddressHead
from radial.stream_decoding import Decoder
from radial.stream_factor_code import VisualChannel
from radial.stream_actions import Alphabet,Spellings
from radial.stream_raster import Tiles


def make(rare=False,wire=False,address=False):
    torch.manual_seed(345)
    cfg=LanguageConfig(width=64,depth=3,repeat=1,heads=4,kv=2,hidden=96,context=26,
                       tail=12288 if rare else 0,tail_rank=32 if rare else 0)
    data=Path(__file__).resolve().parents[1]/'models/glyph-stream'
    codec=StreamCodec.load(data/'bytes.json')
    net=StreamLM(cfg,torch.randperm(cfg.vocabulary)).eval()
    head=AddressHead(64,24).eval() if address else None
    direct=Decoder(net,codec,head,compact=True)
    channel=VisualChannel(Alphabet.native(Spellings(Tiles.load()),codec)) if wire else None
    return direct,Parallel(net,codec,head,channel=channel)


@torch.inference_mode()
@pytest.mark.parametrize('wire,rare,addr',[(True,True,True),(False,True,False),
                                          (True,False,True),(False,False,False)])
def test_all_steps(wire,rare,addr):
    normal,group=make(rare,wire,addr)
    inputs=[Prompt.make(*input_frame(normal.codec,[Turn('user',x)])) for x in (
                'read 中','a','bread bread bread','❆\t字\n呢')]
    inputs+=[Prompt((START,)),Prompt((START,1)),Prompt(tuple([0]*24)),Prompt(tuple([0]*26))]
    results=group.many(inputs,limit=8,requests=True,wire=wire)
    for p,g in zip(inputs,results):
        row=normal.generate(p.ids,p.available or None,limit=8,requests=True,wire=wire)
        assert (row.stop,row.valid_utf8,row.text,row.ids)==(g.stop,g.valid_utf8,g.text,g.ids)
        for u,v in zip(row.trace,g.trace,strict=True):
            assert (u.token,u.address,u.unconstrained)==(v.token,v.address,v.unconstrained)
            assert u.logp==pytest.approx(v.logp,abs=2e-5)
            for k in ('gate','copy_share','address_share'):
                assert getattr(u,k)==pytest.approx(getattr(v,k),abs=5e-6)
    assert results[-1].stop=='context'
    # No other example, including the order of padding, supplies evidence.
    assert group.many(inputs[::-1],limit=8,requests=True,wire=wire)[-1].ids==results[0].ids


@torch.inference_mode()
def test_cached_position_invariance():
    d,g=make(True)
    seq=[Prompt((START,1)),Prompt((START,4,5,6,7)),Prompt((1,2,4))]
    x,_,starts=pack(seq,'cpu')
    state={}
    s=g.fold(x,starts,state)
    for i,p in enumerate(seq):
        v=d.hidden(torch.tensor([p.ids]),{})
        torch.testing.assert_close(s[i,-len(p.ids):],v[0],atol=1e-5,rtol=1e-5)
    for j in range(6):
        s=g.fold(x[:,-1:],starts,state)
        for i,p in enumerate(seq):
            v=d.hidden(torch.tensor([(*p.ids,*[p.ids[-1]]*(j+1))]),{})
            torch.testing.assert_close(s[i,-1],v[0,-1],atol=1e-5,rtol=1e-5)


def test_control_and_padding_rejection():
    _,g=make()
    items=[Prompt((START,)),Prompt((START,4,4))]
    history=[]
    def propose(x):
        logits=torch.zeros(len(x),g.model.cfg.vocabulary)
        i=len(history)
        history.append(i)
        logits[0,(READ,65,FORM,66,END)[i]]=12
        logits[1,FORM]=17
        return logits
    g.readout=propose
    u,v=g.many(items,requests=True,limit=5)
    assert u.ids==(READ,65,FORM,66,END) and u.stop=='eos'
    assert v.ids==(FORM,) and v.stop=='control'
    with pytest.raises(ValueError):
        Prompt((START,),(True,))
    with pytest.raises(ValueError):
        Prompt((START,),('x',))
    with pytest.raises(ValueError):
        g.many([Prompt((1,)*27)])
    with pytest.raises(ValueError):
        g.many([])
