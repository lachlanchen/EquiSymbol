import pytest
import torch

from radial.stream_partner_field import PartnerField
from research.check_stream_partner import same_hidden, transport, common, summarize


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float32,torch.float64])
def test_reconstruct_edit_and_replay(dtype):
    torch.manual_seed(112)
    w=torch.randn(17*8,128).to(dtype)
    head=PartnerField(w,slots=8)
    h=torch.randn(9,128).to(dtype)
    a=transport(head,w)
    b=same_hidden(head,w,h)
    assert a['elements']==17*8*128 and a['max_error']<1e-5
    assert b['interventions']==b['correct_edits']==9 and b['compared']==17*8*9
    assert b['max_edit_error']<1e-4
    assert b['reference_max_abs']<2e-5
    assert b['maximum_changes']==0


def test_rule():
    def record(lat,codes,raw):
        return dict(result=dict(codes=codes,raw=raw,cells=raw,stop='eos'),
                  timing=dict(total=2.,first=.2,increments=[lat]))
    d=record(.1,[0,1],3)
    a={'official':[0,1],'direct':d,'field':record(.125,[0,1],3),
        'scores':dict(positions=3,correct_edits=2,max_edit_error=.004)}
    assert summarize([a])['default']=='field'
    b=dict(a,field=record(.126,[0,1],3))
    assert summarize([b])['default']=='direct'
    c=dict(a,field=record(.1,[0,2],4))
    result=summarize([a,c])
    assert result['default']=='direct' and result['identical_actions']==1
    assert result['scores']==dict(positions=6,correct_edits=4,max_edit_error=.004)
    assert common([1,2],[1,2,3])==2


@torch.inference_mode()
def test_cached_implementation_on_original_hf_generator(monkeypatch):
    import research.check_stream_partner as probe
    from test_stream_partner import available,net
    from PIL import Image
    from radial.stream_partner import Partner,Plane
    from radial.stream_raster import Tiles
    from radial.stream_factor_code import VisualChannel
    from radial.stream_actions import Alphabet,Spellings
    if not available():
        pytest.skip('Local tokenizer missing')
    p=Partner(net(),VisualChannel(Alphabet.qwen(Spellings(Tiles.load()))))
    item=p.make([Plane.photo(Image.new('L',(85,35)),16),'What is the shape?'])
    monkeypatch.setattr(probe,'BUDGET',5)
    actual=probe.official(p,item)
    free=p.generate(item,steps=5).result
    assert actual==list(free.actions)
