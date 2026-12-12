"""Reconstruct page-selection grades using source containment and grouped matrices."""
from collections import defaultdict
import gzip
import hashlib
import os
import time

import numpy as np
import orjson
import torch

from research.stream_focus_data import LOCAL,PUB,ASSETS,corpus,sha,read,write,norm,key
from research.stream_focus_external import official
from radial.stream_focus import Locator
from radial.stream_codec import StreamCodec

SEALED='fffea65cdccb79edde218e9175f9aaacadb12de9a6e63b50177e168c9edcf7e7'
RESULT='d525f29b61ef4aba4c5bdab826590173415b79d0afbc1eb430c47a80f2bf6f39'


def run():
    t=time.monotonic()
    assert sha(PUB/'windows.json')==SEALED
    assert sha(PUB/'result.json')==RESULT
    assert not (PUB/'verification.json').exists()
    freeze=read(PUB/'windows.json')
    assert all(sha(f)==h for f,h in freeze['inputs'].items())
    raw=LOCAL/'windows.jsonl.gz'
    assert sha(raw)==freeze['raw']
    report=read(PUB/'result.json')
    methods=freeze['methods']
    assert report['baseline']=='idf' and len(methods)==7 and len(set(methods))==7
    assert report['freeze']==SEALED and report['primary']==['en','official']
    codec=StreamCodec.load(ASSETS/'bytes.json')
    locator=Locator.load(ASSETS/'focus.safetensors',read(PUB/'fit.json')['model'])
    all_rows=list(corpus('assessment'))
    panel={lang:[x for x in all_rows if x['lang']==lang] for lang in ('en','zh')}
    panel['official']=list(official())
    counts=defaultdict(int)
    answers=defaultdict(list)
    with gzip.open(raw) as data:
        for part,docs in panel.items():
            assert len(docs)==freeze['counts'][part]
            for i,d in enumerate(docs):
                r=orjson.loads(next(data))
                assert r['panel']==part and d['id']==r['id']
                assert r['page']==d['page']==key(d['text']).hex()
                assert d['text'][d['start']:d['stop']]==d['answer']!=''
                donor=next(x for x in docs[i+1:]+docs[:i] if norm(x['question'])!=norm(d['question']))
                assert donor['id']==r['donor']
                outcomes=[]
                for method in methods:
                    record=r['windows'][method]
                    a,b=record['start'],record['stop']
                    assert 0<=a<b<=len(d['text'])
                    sample=d['text'][a:b]
                    assert hashlib.sha256(sample.encode()).hexdigest()==record['sha']
                    symbols=codec.encode(sample)
                    assert 1<=len(symbols)==record['n']<=640
                    assert codec.decode(symbols)==sample
                    if i==0:
                        q=donor if '-exchanged' in method else d
                        view=codec.project(d['text'])
                        result=locator.locate(codec,view,q['question'],method=method.partition('-')[0])
                        assert (result.start,result.stop,result.text,result.tokens)==(a,b,sample,len(symbols))
                        assert result.share==record['share']
                        counts['live_replays']+=1
                    outcomes.append([int(d['start']>=a and d['stop']<=b),
                                     int(sample.find(d['answer'])!=-1),record['seconds']])
                    counts['excerpts']+=1
                answers[part].append((d['group'],outcomes))
                if part!='en':
                    answers[part+'-'+d['tag']].append((d['group'],outcomes))
                short=codec.project(d['question'])
                assert locator.locate(codec,short,donor['question']).text==short.text
                counts['questions']+=1
        assert not data.read()
    worst=0.
    def match(x,y):
        nonlocal worst
        worst=max(worst,float(np.max(np.abs(np.asarray(x)-np.asarray(y)))))
        assert worst<1e-12
    passing={k:True for k in ('learned','idf')}
    assert answers.keys()==report['panels'].keys()
    for panel_name,records in answers.items():
        info=report['panels'][panel_name]
        group=list(dict.fromkeys(g for g,_ in records))
        counts['panels']+=1
        assert (len(group),len(records))==(info['families'],info['n'])
        hits,literals,times=np.moveaxis(np.array([x for _,x in records]),2,0)
        owner=np.array([group.index(g) for g,_ in records])
        weights=(owner[None,:]==np.arange(len(group))[:,None]).astype('f8')
        family=(weights@hits)/weights.sum(axis=1,keepdims=True)
        samples=np.random.Generator(np.random.PCG64(24620)).choice(
                len(group),size=(10000,len(group)),replace=True)
        for j,rule in enumerate(methods):
            x=info['scores'][rule]
            assert x['hit']==hits[:,j].sum() and x['literal']==literals[:,j].sum()
            match(x['median_seconds'],np.percentile(times[:,j],50))
            match(x['p95_seconds'],np.percentile(times[:,j],95))
            match(x['macro'],family[:,j].mean())
        for name,tests in info['comparisons'].items():
            j=methods.index(name)
            if panel_name in report['primary']:
                passing[name]&=len(group)>=16 and np.median(times[:,j])<.2
            for ctrl,test in tests.items():
                k=methods.index(ctrl)
                delta=hits[:,j]-hits[:,k]
                assert (delta>0).sum()==test['gains'] and (delta<0).sum()==test['losses']
                per=family[:,j]-family[:,k]
                match(per.mean(),test['family_gain'])
                interval=np.percentile(per[samples].mean(axis=1),[2.5,97.5])
                match(interval,test['interval'])
                if panel_name in report['primary']:
                    if ctrl in ('first',name+'-exchanged'):
                        passing[name]&=interval[0]>0
                    if ctrl=='idf':
                        passing[name]&=per.mean()>=-.02
                counts['intervals']+=1
    assert all(report['eligibility'][k]['passes']==v for k,v in passing.items())
    assert report['selected']==next((k for k,v in passing.items() if v),None)
    receipt=PUB/'verification.json'
    write(receipt,dict(freeze=SEALED,result=RESULT,code=sha(__file__),counts=dict(counts),
           selected=report['selected'],max_abs_error=worst,run=os.getenv('INVOCATION_ID'),
           seconds=time.monotonic()-t))
    print(sha(receipt),dict(counts),worst,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
