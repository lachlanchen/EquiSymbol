"""Score conventions and closure on artificial transcripts."""
from decimal import Decimal
from types import SimpleNamespace

import pytest

from radial.stream_codec import END,USER
from research.grade_stream_replies import (judge,reading_tokens,read_score,number,
                                        replay,intervals,both,breakdown)
from research.emit_stream_replies import ARMS,MINI


def reply(ids,stop,word,valid=True):
    return dict(ids=ids,logps=[-2.]*len(ids),text=word,valid_utf8=valid,stop=stop)


def test_reading():
    assert reading_tokens('The A-list. A list of trees.', 'en')==['alist','list','of','trees']
    assert reading_tokens('南方的 A-test，2026！','zh')==['南','方','的','atest2026']
    assert read_score('A', ['a'],'en')==(0,0.)
    assert read_score('北湖田田',['北湖田','湖北田'],'zh')==(0,6/7)
    assert read_score('One',['two','the one!'],'en')==(1,1.)


def test_final_numbers():
    assert number('  +１,０２７.００ ')==Decimal(1027)
    assert number(' -0.50 ')==Decimal('-.5')
    for item in ('2 3','3.5x','-1.','2e7','1,00','55,55555','Two = 2','4\n5','NaN',
                 '21.4,7','1,0001','3.2.1'):
        assert number(item) is None
    r=dict(id=1,language='zh',task='mgsm',answers=['2'])
    v=judge(r,dict(id=1,text='02',steps=2,valid=True,lost=5,stop='cap'))
    assert v['exact']==0 and v['correct_content']==1 and v['truncated']==v['cap']==1
    assert judge({**r,'task':'numbers'},dict(id=1,text='02',valid=True,lost=0,stop='eos'))['exact']==0


def test_raw_records():
    codec=SimpleNamespace(decode=lambda ids,errors='strict':bytes(ids).decode(errors=errors))
    assert replay('ordinary',codec,[],reply([END],'eos',''),48)==[]
    replay('ordinary',codec,[],reply([0,USER],'control','\x00'),48)
    replay('ordinary',codec,[],reply([228],'cap','\ufffd',False),1)
    mini=SimpleNamespace(decode=codec.decode,tokenizer=range(256),end=2)
    replay(MINI,mini,[],reply([65,2],'eos','A'),48)
    for bad in (reply([65],'cap','A'),reply([65,END],'eos','C'),
                reply([65,USER,END],'eos','A'),reply([END],'cap','')):
        with pytest.raises(ValueError):
            replay('shared',codec,[],bad,48)
    t=reply([65,END],'eos','A')
    t['trace']=[dict(gate=.8,token=q,unconstrained=q,copy_share=float(q==65),
               logp=-2.,address=0 if q==65 else -1,address_share=float(q==65)) for q in t['ids']]
    assert replay('address',codec,[65],t,48)==t['trace'][:1]
    with pytest.raises(ValueError):
        replay('address',codec,[68],t,48)


def test_percentile_clusters():
    vals=intervals(['a','a','b'],{'difference':[1.,-.5,-.25],'zero':[0,0,0]})
    x=vals['difference']
    assert x['ci95']==[-.25,.25] and x['mean']==.25/3
    assert vals['zero']['ci95']==[0,0] and x['units']==2
    assert x['gains']==1 and x['losses']==2
    with pytest.raises(ValueError):
        both([dict(unit=0,slot=1)]*2,[1,1])


def trial(i,text):
    return dict(id=i,text=text,valid=True,stop='eos',lost=0,steps=2,actions=0,gate=0.,
                copy=0.,primary=0.,majority=0)


def test_assignments():
    rows=[dict(id=4*i+2*j+l,unit=str(i),slot=j,language='en',task='mlqa',
              mode=mode,answers=['apple'],source='apple')
         for i in range(3) for j in (0,1) for l,mode in enumerate(('intact','exchanged'))]
    choices={a:[trial(x['id'],'apple' if a=='address' and x['mode']=='intact'
                 else 'pear') for x in rows] for a in ARMS if a!='corpus'}
    stats=breakdown('mlqa',rows,choices,'address')
    v=stats['en/intact']
    assert v['units']==3 and v['n']==6
    assert v['arms']['address']['both']==3
    assert v['intact_minus_exchange']['both']['address']['ci95']==[1,1]
    assert v['comparisons']['both']['address-ordinary']['gains']==3
    assert stats['en/exchanged']['arms']['address']['both']==0


def test_translation_rotated():
    q=[dict(id=i,unit=str(i),language='en',task='translate',origin='opus',answers=[t])
       for i,t in enumerate(('AB','CC','DD'))]
    v={a:[trial(i,r['answers'][0]) for i,r in enumerate(q)] for a in ARMS if a!='corpus'}
    h=breakdown('translate',q,v,'ordinary')['en/opus']
    assert h['arms'][MINI]['wrong']==0.
    assert h['arms']['address']['chrf']==1.
    assert h['comparisons']['chrf']['ordinary-rotated']['ci95']==[1.,1.]
