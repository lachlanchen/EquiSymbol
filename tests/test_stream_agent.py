from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image
import pytest
import torch

from radial.stream_agent import Assistant, Turn, whole_history
from radial.stream_codec import V
from radial.stream_dialogue import input_frame
from radial.stream_input import Input
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_raster import Tiles
from radial.stream_structure import Structure
from research.evaluate_stream_packet import posterior, assignments


@pytest.fixture(scope='module')
def app():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    cfg=LanguageConfig(depth=2,width=32,hidden=64,heads=4,kv=2,
                       tail=8192,tail_rank=16,context=112)
    return Assistant(Input.load(),StreamLM(cfg,torch.randperm(V)),
                     tiles=Tiles.load(),locator=Structure()).eval()


def test_shared_surface(app):
    text='A 王\n床 㐀𠀋 🥁\t'
    view=app.inspect(text)
    sheet=app.visualize(text)
    answers=[]
    for variant in (sheet,view,sheet.png,app.pages(text),{'sheet':sheet.png},
                    {'ids':view.ids},{'codepoints':list(map(ord,text))},app.symbols(text)):
        out=app(variant,limit=3,wire=True)
        assert out.observation.text==text
        assert out.observation.ids==view.ids
        assert app.inspect(out.sheets).ids==out.output.ids
        assert app.inspect(out.sheet).text==out.generated
        answers.append((out.prefix,out.available,out.reply))
    assert all(a==answers[0] for a in answers)
    with pytest.raises(ValueError):
        app.inspect(replace(view,text='wrong'))
    with pytest.raises(ValueError):
        app.inspect(replace(view,alphabet='wrong'))


def test_automatic_grid_is_exact(app):
    sheet=app.visualize('甲')
    z=np.array(Image.open(BytesIO(sheet.png)))
    assert app.inspect(z).source=='tiles'
    z[0,1]=254
    assert app.inspect(z).source!='tiles'
    with pytest.raises(ValueError):
        app.inspect({'sheet':Image.fromarray(z)})
    assert app.inspect(app.visualize(' ').png).source!='tiles'
    assert app.inspect(app.visualize(' ')).text==' '
    for value in ({'ids':[1],'sheet':sheet.png},{'codepoints':[0xd811]}):
        with pytest.raises(ValueError):
            app.inspect(value)


def test_multiple_pages(app):
    text='a'*16383+'甲乙'
    p=app.pages(text)
    assert len(p)==2 and app.inspect(p).text==text
    assert app.inspect(app.pages('')).text==''


def test_narrowing_and_history(app):
    doc='林中草木，有村落。'*120
    q='Where?'
    text=app(doc,question=q,limit=4)
    image=app(app.visualize(doc),question=app.visualize(q),limit=4)
    assert text.excerpt is not None and text.excerpt.method=='structure'
    assert len(text.prefix)+3<=112
    assert text.reply==image.reply and text.excerpt==image.excerpt
    assert text.prefix==image.prefix and image.observation.text==doc
    assert app(doc,limit=4).excerpt.method=='recent'
    with pytest.raises(ValueError):
        app.prepare('123',q*150)
    with pytest.raises(ValueError):
        app.prepare('123',' ')
    small=[Turn('user','Hello!'),Turn('history','Yes')]
    history=[Turn('user',doc),Turn('assistant','Answer')]+small
    _,messages,_,removed=app.prepare(q,history=history,limit=8)
    assert removed==2 and messages==small+[Turn('user',q)]
    assert tuple(input_frame(app.codec,messages)[0])==app(q,history=history,limit=8).prefix
    for bad in ([Turn('source','x')],[Turn('assistant','x')],[Turn('user','x')]):
        with pytest.raises(ValueError):
            whole_history(app.codec,bad,10)


def test_paired_mass_preserves_width_and_log_tail():
    np.testing.assert_allclose(np.exp(posterior([0,0,0],137,96)),[.5,.5])
    np.testing.assert_allclose(np.exp(posterior([0,0,0],137,131)),[7/9,2/9])
    a=posterior([0,-2000],128,64)
    assert a==[0.,-2000.]
    result=assignments([a,a,a,a[::-1],a[::-1],a])
    assert (result['correct'],result['wrong'],result['tied'],result['independent_both'])==(1,1,1,1)
