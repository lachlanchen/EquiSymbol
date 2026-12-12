from io import BytesIO
from types import SimpleNamespace as Obj

from PIL import Image
import pytest

from radial.stream_capture import Capture
from radial.stream_consult import attach, head, visual, stock_parts
from radial.stream_folio import Folio, Glyph
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_open_model import history_rows, Request, pick_indices
from radial.stream_precision import PackedLM
from radial.stream_small import logical
from radial.stream_shelf import Page


def test_count():
    c=LanguageConfig(width=128,depth=2,hidden=256,vocabulary=1024,tail=512,tail_rank=64)
    model=StreamLM(c).eval()
    for mode in ('int8','mixed'):
        x=PackedLM(c,mode,None,model)
        assert logical(x)==sum(t.numel() for t in model.parameters())
        assert logical(x)>sum(t.numel() for t in x.parameters())


def cell(pixel=34,text=None):
    pic=Image.new('L',(15,16),pixel)
    return Glyph.from_image(pic,text=text)


class Shelf:
    tiles=True
    def picture(self,item):
        out=BytesIO()
        Image.new('RGB',(32,32),item['colour']).save(out,format='PNG')
        return out.getvalue()


def capture(text,form='typed'):
    return Capture(Obj(text=text,ids=(),sign=None),Folio(tuple(cell(34,t) for t in text)),form)


PAGE=Page('歬',(),({'stage':'seal','source':'example','colour':'red'},),'x')


def test_addresses_and_roles():
    mock=Obj(locator=None)
    q=Request(capture('歬?'),None,())
    v=visual(mock,q)
    full,refs=attach(v,q,Shelf(),PAGE)
    assert 'G1' not in v.parts[0]
    assert full[-1]=='歬?'
    assert stock_parts(q)==['歬?']
    assert len(refs.items)==1 and refs.credits[0].label=='seal'
    assert '[G1] seal' in full[-3]
    assert refs.items.cells[0].original().getpixel((0,0))[:3]==(255,0,0)
    doc=Request(capture('abc'),capture('歬?'),())
    v=visual(mock,doc)
    p,b=attach(v,doc,Shelf(),PAGE)
    assert '[G4] seal' in p[-3]
    assert [z.origin for z in b.credits]==['input']*3+['record']
    assert p[-1].endswith('歬?')
    assert stock_parts(doc)==['abc','\n\n','歬?']
    assert [(z.role,z.text) for z in Request(doc.seen,None,(('q','a'),)).turns()]==[
            ('user','q'),('history','a')]


def test_original_and_unknowns():
    f=Folio((cell(),cell(127)))
    q=Request(Capture(Obj(text='\ufffc\ufffc',ids=(),sign=None),f,'folio'),capture('copy'),())
    view=visual(Obj(locator=None),q)
    assert not view.exact and 'G1' in view.parts[0]
    words,b=attach(view,q,None,None)
    assert b.items==f and len(b.credits)==2
    assert all('Estimated reading' not in x for x in words if isinstance(x,str))
    assert stock_parts(q)[0].slots==2
    assert len(attach(view,q,Shelf(),PAGE)[1].items)==3
    assert pick_indices(capture('0123456789'),Obj(start=6,stop=9),cap=5)==tuple(range(5,10))
    with pytest.raises(ValueError):
        pick_indices(q.seen,cap=0)


def test_generated_request_and_history():
    def key(s,stop='eos'):
        return head(Obj(result=Obj(text=s,stop=stop)))
    assert key(' 山\n')=='山'
    assert key('-less')=='-less'
    assert not key('-')
    assert not key(None) and not key('word\nword') and not key('x','cap')
    for rows in (None,['system'],[('a',None)],[['x','y']]*17):
        with pytest.raises(ValueError):
            history_rows(rows)
