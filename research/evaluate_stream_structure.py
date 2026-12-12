"""Freeze long-page reader choices before access to any answer coordinates."""
from collections import defaultdict
from functools import lru_cache
import argparse
import gzip
import hashlib
import os
import resource
import time

import numpy as np
import orjson
import torch

from radial.stream_codec import StreamCodec
from radial.stream_focus import Locator,SPAN,describe,lexical,select,extract
from radial.stream_structure import Structure,geometry
from research.stream_focus_data import corpus,read,write,sha,ASSETS,PUB
from research.train_stream_focus import RESULT as LEXFIT,ASSET
from research.evaluate_stream_focus import panels as original_panels
from research.stream_layout_panel import BASE,FILES,packets
from research.train_stream_structure import FIT,WEIGHTS,components,inputs

WINDOWS=BASE/'windows.json'
OUTPUTS=FILES/'excerpts.jsonl.gz'
REPORT=BASE/'result.json'
SEED=24652
TRIALS=10000
ARMS=('first','last','idf','original','structure','exchange')


def sources():
    rows=list(corpus('fit'))
    labels,folds=components(rows)
    for lang in ('en','zh'):
        for k in range(4):
            subset=[(r,labels[i]) for i,r in enumerate(rows) if r['lang']==lang and folds[i]==k]
            yield f'cross-{lang}',k,subset
    for name,part in original_panels():
        yield name,None,[(r,r['group']) for r in part]
    yield 'packets',None,[(r,r['group']) for r in packets()]


def donors(rows):
    for i,(x,_) in enumerate(rows):
        j=(i+1)%len(rows)
        while rows[j][0]['qhash']==x['qhash']:
            if i==j:
                raise ValueError('No exchange possible')
            j=(j+1)%len(rows)
        yield rows[j][0]


def evidence():
    r=read(FIT)
    assert inputs()==r['inputs'] and r['epochs']==10
    files=[FIT,LEXFIT,ASSET,'research/evaluate_stream_structure.py',
           'research/evaluate_stream_focus.py',PUB/'windows.json',PUB/'result.json']
    assert read(LEXFIT)['model']==sha(ASSET)
    for n,entry in r['exports'].items():
        p=WEIGHTS if n==WEIGHTS.name else FILES/n
        assert sha(p)==entry['sha256']
        if n!=WEIGHTS.name:
            k=int(n.split('-')[-1][0])
            test=sum(v[str(k)]['rows'] for v in r['folds'].values())
            assert entry['n']==8192-test
    return {str(f):sha(f) for f in files}


def load_models(k):
    detail=read(FIT)['exports']
    if k is None:
        return Locator.load(ASSET,read(LEXFIT)['model']),Structure.load(WEIGHTS,detail[WEIGHTS.name]['sha256'])
    nets=[]
    for cls,name in ((Locator,'original'),(Structure,'structure')):
        p=FILES/f'{name}-{k}.safetensors'
        nets.append(cls.load(p,detail[p.name]['sha256']))
    return nets


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def record(piece,s=None):
    return dict(start=piece.start,stop=piece.stop,sha=fingerprint(piece.text),
                n=piece.tokens,seconds=s,share=piece.share)


@torch.inference_mode()
def emit(pin):
    if WINDOWS.exists() or OUTPUTS.exists():
        raise FileExistsError(WINDOWS)
    assert sha(FIT)==pin
    bound=evidence()
    t=time.monotonic()
    codec=StreamCodec.load(ASSETS/'bytes.json')
    project=lru_cache(maxsize=128)(codec.project)
    progress=[]
    part=OUTPUTS.with_suffix('.partial')
    with part.open('wb') as handle,gzip.GzipFile('',mode='wb',fileobj=handle,mtime=0) as out:
        for label,k,rows in sources():
            old,net=load_models(k)
            for i,((x,group),donor) in enumerate(zip(rows,donors(rows),strict=True)):
                stream=project(x['text'])
                q=x['question']
                challenge=donor['question']
                assert len(stream.ids)==x['n'] and x['n']>1024 and challenge!=q
                choices={}
                if k is not None:
                    # One shared lexical feature pass in cross-validation.
                    view=describe(stream,q)
                    z=geometry(stream,view,q)
                    choices['first']=record(extract(codec,stream,0,SPAN,'first'))
                    choices['last']=record(extract(codec,stream,x['n']-SPAN,SPAN,'last'))
                    choices['idf']=record(extract(codec,stream,lexical(view,SPAN,'idf'),SPAN,'idf'))
                    for a,obj,y in (('original',old,view.features),('structure',net,z)):
                        score=obj(torch.from_numpy(y)).numpy()
                        offset,prob=select(score,len(stream.ids),SPAN)
                        choices[a]=record(extract(codec,stream,offset,SPAN,a,prob))
                    choices['exchange']=record(net.locate(codec,stream,challenge))
                    if i<2:
                        assert choices['structure']==record(net.locate(codec,stream,q))
                        assert choices['original']==record(old.locate(codec,stream,q))
                else:
                    # Timed external calls are independent and include all features.
                    arms=ARMS if label=='packets' else ('structure','exchange')
                    pos=i%len(arms)
                    for a in arms[pos:]+arms[:pos]:
                        reader,method=(net,'structure') if a in ('exchange','structure') else (
                            old,'learned' if a=='original' else a)
                        current=challenge if a=='exchange' else q
                        tick=time.perf_counter()
                        piece=reader.locate(codec,stream,current,method=method)
                        choices[a]=record(piece,time.perf_counter()-tick)
                out.write(orjson.dumps(dict(id=x['id'],page=x['page'],group=group,panel=label,
                         fold=k,donor=donor['id'],windows=choices))+b'\n')
                if (i+1)%500==0:
                    print(label,k,i+1,round(time.monotonic()-t,2),flush=True)
            project.cache_clear()
            progress.append(dict(panel=label,fold=k,n=len(rows)))
            print(progress[-1],round(time.monotonic()-t,2),flush=True)
    assert bound==evidence()
    part.replace(OUTPUTS)
    write(WINDOWS,dict(inputs=bound,selection=progress,ledger=sha(OUTPUTS),run=os.getenv('INVOCATION_ID'),
                  seconds=time.monotonic()-t,peak_kib=resource.getrusage(0).ru_maxrss))
    print('sealed',sha(WINDOWS),flush=True)


def summarize(rows):
    groups=list(dict.fromkeys(r[0] for r in rows))
    owner={v:i for i,v in enumerate(groups)}
    ids=np.array([owner[r[0]] for r in rows])
    count=np.bincount(ids)
    scores={}
    hits={}
    for arm in ARMS:
        hits[arm]=np.asarray([r[1][arm][0] for r in rows],dtype=int)
        times=[r[1][arm][2] for r in rows if r[1][arm][2] is not None]
        small=np.bincount(ids,weights=hits[arm])/count
        scores[arm]=dict(hit=int(hits[arm].sum()),macro=float(small.mean()),
              literal=sum(r[1][arm][1] for r in rows),median_seconds=float(np.median(times)) if times else None)
    deltas={}
    keys=[arm for arm in ARMS if arm!='structure']
    group_values=[]
    for a in keys:
        diff=hits['structure']-hits[a]
        balanced=np.bincount(ids,weights=diff)/count
        group_values.append(balanced)
        deltas[a]=dict(mean=float(balanced.mean()),gain=int((diff>0).sum()),loss=int((diff<0).sum()))
    rng=np.random.default_rng(SEED)
    # Generate one sequence of resamples, bounded in memory, for all comparisons.
    sampled=[]
    for _ in range(TRIALS//200):
        draws=rng.integers(len(groups),size=(200,len(groups)))
        sampled.append(np.array([v[draws].mean(axis=1) for v in group_values]))
    ranges=np.quantile(np.hstack(sampled),[.025,.975],axis=1)
    for i,a in enumerate(keys):
        deltas[a]['interval']=ranges[:,i].tolist()
    return dict(n=len(rows),groups=len(groups),scores=scores,comparisons=deltas)


def decision(results):
    gates={}
    for k in ('cross-en','cross-zh'):
        info=results[k]
        c=info['comparisons']
        gates[k]=dict(groups=info['groups']>=32,first=c['first']['interval'][0]>0,
          exchange=c['exchange']['interval'][0]>0,lexical=c['idf']['mean']>=-.02,
          matched=c['original']['mean']>=-.02,
          improved=k=='cross-en' or c['original']['interval'][0]>0)
    for k in ('en','official','zh','packets'):
        info=results[k]
        c=info['comparisons']
        gates[k]=dict(fast=info['scores']['structure']['median_seconds']<.2)
        if k=='packets':
            gates[k].update(groups=info['groups']>=64,first=c['first']['interval'][0]>0,
                             exchange=c['exchange']['interval'][0]>0)
        elif k!='zh':
            gates[k].update(first=c['first']['mean']>=-.02,original=c['original']['mean']>=-.02)
    return gates,all(all(a.values()) for a in gates.values())


def grade(pin):
    if REPORT.exists():
        raise FileExistsError(REPORT)
    assert sha(WINDOWS)==pin and read(WINDOWS)['ledger']==sha(OUTPUTS)
    assert read(WINDOWS)['inputs']==evidence()
    previous=FILES.parent/'windows.jsonl.gz'
    assert read(PUB/'windows.json')['raw']==sha(previous)
    codec=StreamCodec.load(ASSETS/'bytes.json')
    data=defaultdict(list)
    counts=defaultdict(int)
    with gzip.open(previous) as ref,gzip.open(OUTPUTS) as f:
        for label,k,rows in sources():
            for (r,g),donor in zip(rows,donors(rows),strict=True):
                out=orjson.loads(next(f))
                assert (out['id'],out['page'],out['group'],out['panel'],out['fold'],out['donor'])==(
                    r['id'],r['page'],g,label,k,donor['id'])
                windows=out['windows']
                if k is None and label!='packets':
                    frozen=orjson.loads(next(ref))
                    assert (frozen['id'],frozen['donor'])==(r['id'],donor['id'])
                    windows.update({x:frozen['windows'][x] for x in ('first','last','idf')})
                    windows['original']=frozen['windows']['learned']
                a,b=r['start'],r['stop']
                assert r['text'][a:b]==r['answer']!='' and set(windows)==set(ARMS)
                outcomes={}
                for name,w in windows.items():
                    i,j=w['start'],w['stop']
                    text=r['text'][i:j]
                    assert 0<=i<j<=len(r['text']) and fingerprint(text)==w['sha']
                    assert 0<len(codec.encode(text))==w['n']<=SPAN
                    outcomes[name]=(int(i<=a and b<=j),int(r['answer'] in text),w['seconds'])
                    counts['windows']+=1
                tags=[label]
                if r['lang']=='zh':
                    tags.append(label+'-'+r['tag'])
                if k is not None:
                    tags.append(label+f'-fold{k}')
                for tag in tags:
                    data[tag].append((g,outcomes))
                counts['questions']+=1
        assert not f.read() and not ref.read()
    reports={k:summarize(records) for k,records in data.items()}
    for name in ('en','zh','official'):
        assert reports[name]['scores']['original']['hit']==read(PUB/'result.json')['panels'][name]['scores']['learned']['hit']
    tests,use=decision(reports)
    write(REPORT,dict(freeze=pin,totals=counts,panels=reports,checks=tests,deploy=use,
                      seed=SEED,draws=TRIALS,run=os.getenv('INVOCATION_ID')))
    for name in ('cross-en','cross-zh','en','official','packets'):
        print(name,{a:v['hit'] for a,v in reports[name]['scores'].items()},flush=True)
    print('deployment',use,sha(REPORT),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['emit','grade'])
    parser.add_argument('pin')
    args=parser.parse_args()
    torch.set_num_threads(1)
    (emit if args.action=='emit' else grade)(args.pin)
