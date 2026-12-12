import numpy as np
import pytest
import torch

from radial.stream_codec import END,USER,START,ASSISTANT
from radial.stream_language import StreamLM,LanguageConfig
from radial.stream_pointer import AddressHead
from research.stream_choice_roster import Card,chat_ids,request,ALPH
from research.stream_exam_kit import System,native_codec
from research.stream_exam_runtime import bounded,Evaluation
from research.emit_stream_choices import process
from research.grade_stream_choices import prefer,grade,letter,sample


def card(j=0):
    return Card('arc',j,'x','Question: 唯一 red?\nAnswer:','Which has a red cover?',('this','Α','龍'), '龍')


def test_wire_never_calls_gold():
    c=card()
    codec=native_codec()
    r=request(c,codec,'native')
    assert 'keys' not in r and c.labels()['keys']==[2] and r['merged']==0
    assert 'A. Α' in c.ask(1) and 'C. this' in c.ask(1)
    prompt,lost=chat_ids('天下第一 '*3000,codec,'native',8)
    assert lost>0 and len(prompt)==1016
    assert prompt[:2]==[START,USER] and prompt[-2:]==[END,ASSISTANT]
    ids0=codec.encode('hello')
    s='who?\nuser: '
    prompt,_=chat_ids(s,codec,'native',8)
    assert prompt[2:-2]==codec.encode(s)
    assert prefer([1.2,2.0],[2,8])[0]==[0,1]
    for wrong in ('a','A.','2','(A)','A and B','All','Z'):
        assert letter(wrong,3,1)==(-1,-1)


def test_groups_batched_uncertainty():
    values=np.array([[1,-1],[1,1],[1,-1],[1,1]])
    res=sample(['a','a','a','a'],values,n=347)
    assert res[0]['ci95']==[1,1] and res[1]['ci95']==[0,0]
    anti=sample(['x','y','x','y'],values,n=1111)
    assert anti[1]['ci95']==[-1.,1.]
    assert list(bounded([10,4,7,1],positions=12,max_batch=3))==[[3,1],[2],[0]]


def test_uppercase_and_stops():
    codec=native_codec()
    item=card()
    cases=[]
    for j,s in enumerate(['C','C.','C','c',' B']):
        tok=codec.encode(s)+[END] if j!=2 else codec.encode('C')*8
        t=codec.decode(tok[:-1] if j!=2 else tok)
        cases.append(dict(collection='arc',index=j,letter=dict(ids=tok,stop='eos' if j!=2 else 'cap',
            text=t,logps=[-1.]*len(tok),valid_utf8=True)))
    inputs=[request(card(i),codec,'native') for i in range(5)]
    labels=[card(i).labels() for i in range(5)]
    stats,scores,_=grade(cases,inputs,labels,'ordinary',codec,dict(plain=False,letter=True,rotated=False))
    assert stats['letter']==1 and stats['letter_emitted']==2
    assert stats['letter_cap']==1
    cases[1]['letter']['text']='C'
    with pytest.raises(AssertionError):
        grade(cases,inputs,labels,'ordinary',codec,dict(plain=False,letter=True,rotated=False))


def test_address_causal_vs_single():
    torch.manual_seed(334)
    codec=native_codec()
    requests=[request(card(0),codec,'native'),request(
        Card('arc',1,'x','How long is this text? You have ten seconds.','What number?',('十','two','3'),'3'),
        codec,'native')]
    net=StreamLM(LanguageConfig(width=32,heads=4,kv=2,hidden=48,depth=2,tail=4096,tail_rank=16)).eval()
    head=AddressHead(32,8).eval()
    model=System('address','',codec,net,head,'test')
    outputs,audit,_=process(model,requests,dict(plain=True,letter=True,rotated=True))
    assert len(outputs)==len(audit)==2
    assert all(t['letter']['same'] and t['rotated']['same'] and t['max_drift']<.001 for t in audit)
    model.head=None
    logits=Evaluation(model).plain(requests)
    assert logits==[row['nats'] for row in outputs]
