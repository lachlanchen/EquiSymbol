"""Two synthetic pages. Simulate generated calls without reading reserved requests."""
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from radial.stream_dialogue import Turn,encode_turn
from radial.stream_codec import END
from radial.stream_decoding import Emission,Step
from radial.stream_shelf import Page
from radial.stream_partner import request,Sequence,Step as PStep,CLOSE,ENTRIES
from radial.stream_open_model import OpenModel
from radial.stream_actions import Spellings,Alphabet
from radial.stream_factor_code import VisualChannel
from radial.stream_output import output

from research.stream_entry_pairs import digest
from research.package_stream_chat import CAMERA,UPDATED
from research.emit_stream_entry_pairs import examine,measured,page_digest
from research.grade_stream_entry_pairs import inspect_one,compare,lexemes,ALL,report


class Library:
    tiles=True
    def __init__(self):
        self.docs=dict()
        for k,v in (('aa','a word'),('bb','a word about coffee')):
            self.docs[k]=Page(k,({'title':'test','facts':{'one':v}},),
                    ({'stage':'abc','source':'test','shade':len(v)},),k)

    def picture(self,item):
        f=BytesIO()
        Image.new('L',(17,18),item['shade']).save(f,format='PNG')
        return f.getvalue()

    def lookup(self,key,field='entry'):
        return self.docs.get(key) if field=='entry' else None


class Local:
    def __init__(self,codec):
        self.vocab=codec
        self.history=[]

    def generate(self,prefix,marks,*,requests=False,**kwargs):
        self.history.append((tuple(prefix),tuple(marks)))
        ids=(encode_turn(self.vocab,Turn('lookup',self.title,'entry'))[1:] if requests
             else self.vocab.encode('ans')+[END])
        return Emission(self.vocab.decode([x for x in ids if x<END]),tuple(ids),'eos',True,
                   len(prefix),tuple(Step(i,-1.,i,.2,0.,-1,0.) for i in ids))


class Partner:
    def __init__(self,agent):
        self.channel=VisualChannel(Alphabet.qwen(Spellings(agent.model.tiles)))
        self.dest=agent.channel
        self.history=[]

    def make(self,parts,**kwargs):
        return request(self.channel,parts,**kwargs)

    def generate(self,x,steps,bank=None):
        self.history.append(x)
        ids=list(self.channel.text(self.title if steps==36 else 'ans').addresses)+[CLOSE]
        r=output(self.channel,ids,'eos',bank=bank,destination=self.dest,entries=ENTRIES)
        return Sequence(r,x,tuple(PStep(i,i,-1.) for i in ids),'direct')


@pytest.fixture(scope='module')
def agent():
    if not UPDATED.exists():
        pytest.skip('Camera release absent')
    try:
        a,_=OpenModel.load(UPDATED,expected=CAMERA,with_shelf=False)
    except (FileNotFoundError,ValueError) as e:
        if isinstance(e,FileNotFoundError) or 'Unavailable' in str(e):
            pytest.skip('Local weights unavailable')
        raise
    a.mode='dialogue'
    a.model._session=Local(a.model.codec)
    a.model.shelf=Library()
    a.partner=Partner(a)
    yield a
    a.model.shelf=None
    a.close()


@pytest.mark.parametrize('mode',['native','with_partner'])
@pytest.mark.parametrize('good',[True,False])
def test_swap(agent,mode,good):
    mock=agent.model.decoder if mode=='native' else agent.partner
    mock.title='aa' if good else 'bb'
    mock.history.clear()
    docs=agent.model.shelf.docs
    row=dict(id=[1,0],question='Which word?',target=digest('aa'),page=page_digest(docs['aa']),
             donor='bb',donor_sha=page_digest(docs['bb']))
    recorded=json.loads(json.dumps(examine(agent,row,mode)))
    assert recorded['interrupted'] is good
    n=measured([recorded])
    assert n['visits']==1 and n['responses']==(4 if good else 2)
    assert len(mock.history)==n['visits']+n['responses']
    def check():
        return inspect_one(mode,agent.partner.channel,'direct',agent,row,recorded)
    obs=check()
    assert [s['text'] for s in obs.values()]==['ans']*4
    assert obs['missing']['page']==(None if good else docs['bb'])
    assert obs['exchanged']['page']==docs['bb']
    recorded['replies']['intact']['output']['utf8_hex']='BAD'
    with pytest.raises(ValueError):
        check()


def test_grades():
    q=dict(head='aa',questions=[dict(reference='12 人',language='en',length=2),
                               dict(reference='中文!',language='zh',length=14)],family='f',group='books')
    def credit(word,stop='eos',j=0):
        return compare(q,j,dict(text=word,page=None,stop=stop,valid=True,head='aa',hit=True))
    assert credit('12  人')['exact']==1
    assert credit('12 人','cap')['exact']==0
    assert credit('中文!')['other']==1
    assert credit('12 人及')['contains']==1
    assert credit('这份词典没有收录aa。')['refuse']==1
    assert credit('不知道')['possible_refusal']==1
    assert lexemes('A-tree.旅行 𠮷')==['a','-','tree','.','旅','行','𠮷']
    stats=report([q],{k:[credit('１２ 人'),credit('中文！' if k=='native' else '',j=1)] for k in ALL})
    assert stats['paired']['native-native_missing']['ci95']==[1.,1.]
    assert stats['individual']['native-native_missing']['ci95']==[.5,.5]
