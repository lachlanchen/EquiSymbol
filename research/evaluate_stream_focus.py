"""Measure the actual excerpts. Freeze both original and exchanged offsets before scoring."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import math
import os
import resource
import time

import numpy as np
import orjson
import torch

from radial.stream_codec import StreamCodec
from radial.stream_focus import Locator,SPAN
from research.stream_focus_data import REPORT,LOCAL,PUB,ASSETS,corpus,sha,read,write
from research.stream_focus_external import official,EXTERNAL
from research.train_stream_focus import RESULT as FIT,ASSET,verified


RAW=LOCAL/'windows.jsonl.gz'
FREEZE=PUB/'windows.json'
RESULT=PUB/'result.json'
SEED=24620


def arms(baseline):
    return ('first','last','overlap','idf','learned','learned-exchanged',baseline+'-exchanged')


def panels():
    data=list(corpus('assessment'))
    for lang in ('en','zh'):
        yield lang,[r for r in data if r['lang']==lang]
    yield 'official',list(official())


def public_input(row):
    return {k:row[k] for k in ('id','group','text','page','tag','lang','question','qhash','n')}


def rotate(rows,i):
    for d in range(1,len(rows)):
        j=(i+d)%len(rows)
        if rows[i]['qhash']!=rows[j]['qhash']:
            return j
    raise ValueError('Missing donor')


def bindings():
    info=read(FIT)
    assert verified()==info['inputs'] and info['model']==sha(ASSET)
    assert info['baseline']==max(('overlap','idf'),
                    key=lambda k:(info['fixed'][k]['equal'],k=='idf'))
    assert info['chosen']==max(info['epochs'],key=lambda r:(
                    r['internal']['coverage']['equal'],-r['internal']['nats']['equal']))['epoch']
    return {str(p):sha(p) for p in (FIT,ASSET,EXTERNAL,REPORT,'research/evaluate_stream_focus.py')}


def timed(net,codec,stream,question,rule):
    t=time.perf_counter()
    piece=net.locate(codec,stream,question,method=rule)
    duration=time.perf_counter()-t
    assert stream.text[piece.start:piece.stop]==piece.text
    ids=codec.encode(piece.text)
    assert 0<len(ids)==piece.tokens<=SPAN and codec.decode(ids)==piece.text
    assert piece.method==rule and piece.original==len(stream.ids)
    return dict(start=piece.start,stop=piece.stop,sha=sha256(piece.text.encode()).hexdigest(),
               seconds=duration,n=piece.tokens,share=piece.share)


def emit():
    if RAW.exists() or FREEZE.exists():
        raise FileExistsError('Keep the first completed release')
    begin=time.monotonic()
    inputs=bindings()
    codec=StreamCodec.load(ASSETS/'bytes.json')
    card=read(FIT)
    methods=arms(card['baseline'])
    net=Locator.load(ASSET,card['model'])
    counts={}
    times=[]
    ledger=[]
    for part,full in panels():
        records=[public_input(x) for x in full]
        for i,item in enumerate(records):
            stream=codec.project(item['text'])
            assert len(stream.ids)==item['n']>1024
            donor=records[rotate(records,i)]
            readings={}
            offset=i%len(methods)
            for arm in methods[offset:]+methods[:offset]:
                question=donor if arm.endswith('-exchanged') else item
                readings[arm]=timed(net,codec,stream,question['question'],arm.split('-')[0])
            ledger.append(dict(id=item['id'],panel=part,donor=donor['id'],page=item['page'],windows=readings))
            mini=codec.project(item['question'])
            t=time.perf_counter()
            short=net.locate(codec,mini,donor['question'])
            times.append(time.perf_counter()-t)
            assert short.method=='full' and short.text==item['question'] and short.tokens==len(mini.ids)
            if i%100==0:
                print(part,i,round(time.monotonic()-begin,2),flush=True)
        counts[part]=len(records)
    assert inputs==bindings()
    partial=RAW.with_suffix('.part')
    with partial.open('wb') as handle,gzip.GzipFile('',mode='wb',fileobj=handle,mtime=0) as f:
        for row in ledger:
            f.write(orjson.dumps(row)+b'\n')
    partial.replace(RAW)
    record=dict(inputs=inputs,raw=sha(RAW),counts=counts,methods=methods,
        short=dict(n=len(times),median=float(np.median(times))),seconds=time.monotonic()-begin,
        peak_kib=resource.getrusage(0).ru_maxrss,run=os.getenv('INVOCATION_ID'))
    write(FREEZE,record)
    print('frozen',sha(FREEZE),record['short'],flush=True)


def contrast(rows,arm,control,draws):
    delta=np.array([r['hit'][arm]-r['hit'][control] for r in rows])
    groups=defaultdict(list)
    for r,d in zip(rows,delta,strict=True):
        groups[r['group']].append(d)
    diff=np.asarray([np.mean(v) for v in groups.values()])
    return dict(family_gain=float(diff.mean()),interval=np.quantile(diff[draws].mean(1),[.025,.975]).tolist(),
                gains=int((delta>0).sum()),losses=int((delta<0).sum()))


def summarize(rows,methods,fixed):
    groups=defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    scores={}
    for a in methods:
        latency=[row['seconds'][a] for row in rows]
        scores[a]=dict(hit=sum(row['hit'][a] for row in rows),
          macro=float(np.mean([np.mean([r['hit'][a] for r in q]) for q in groups.values()])),
          literal=sum(row['literal'][a] for row in rows),
          median_seconds=float(np.median(latency)),p95_seconds=float(np.quantile(latency,.95)))
    rng=np.random.default_rng(SEED)
    sel=rng.integers(0,len(groups),(10000,len(groups)))
    comparisons={}
    for a in ('learned',fixed):
        comparisons[a]={b:contrast(rows,a,b,sel)
                     for b in ('first','last',a+'-exchanged',fixed) if b!=a}
    result=dict(n=len(rows),families=len(groups),scores=scores,comparisons=comparisons)
    print(result['n'],{k:v['hit'] for k,v in scores.items()},flush=True)
    return result


def grade(external):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    assert external==sha(FREEZE)
    state=read(FREEZE)
    assert bindings()==state['inputs'] and sha(RAW)==state['raw']
    methods=state['methods']
    fixed=read(FIT)['baseline']
    codec=StreamCodec.load(ASSETS/'bytes.json')
    results={}
    with gzip.open(RAW) as f:
        for part,records in panels():
            assert len(records)==state['counts'][part]
            rows=[]
            for i,record in enumerate(records):
                output=orjson.loads(next(f))
                assert (output['id'],output['page'],output['panel'])==(record['id'],record['page'],part)
                assert output['donor']==records[rotate(records,i)]['id']
                a,b=record['start'],record['stop']
                assert record['text'][a:b]==record['answer']
                assert set(output['windows'])==set(methods)
                hit,literal,seconds={},{},{}
                for rule,window in output['windows'].items():
                    x,y=window['start'],window['stop']
                    excerpt=record['text'][x:y]
                    assert 0<=x<y<=len(record['text'])
                    assert sha256(excerpt.encode()).hexdigest()==window['sha']
                    assert 0<len(codec.encode(excerpt))==window['n']<=SPAN
                    hit[rule]=int(x<=a and b<=y)
                    literal[rule]=int(record['answer'] in excerpt)
                    assert literal[rule]>=hit[rule]
                    seconds[rule]=window['seconds']
                rows.append(dict(group=record['group'],tag=record['tag'],hit=hit,literal=literal,seconds=seconds))
            if rows:
                results[part]=summarize(rows,methods,fixed)
                if part!='en':
                    for tag in ('search','zhidao'):
                        small=[r for r in rows if r['tag']==tag]
                        if small:
                            results[part+'-'+tag]=summarize(small,methods,fixed)
        assert not f.read()
    primary=['en','zh' if results.get('zh',{}).get('families',0)>=16 else 'official']
    eligibility={}
    for a in ('learned',fixed):
        per={}
        for k in primary:
            v=results[k]
            c=v['comparisons'][a]
            per[k]=dict(n=v['families']>=16,
                       first=c['first']['interval'][0]>0,
                       question=c[a+'-exchanged']['interval'][0]>0,
                       fixed=(a==fixed or c[fixed]['family_gain']>=-.02),
                       fast=v['scores'][a]['median_seconds']<.20)
        eligibility[a]=dict(checks=per,passes=all(all(x.values()) for x in per.values()))
    winner=next((a for a in ('learned',fixed) if eligibility[a]['passes']),None)
    write(RESULT,dict(freeze=external,seed=SEED,draws=10000,baseline=fixed,
                   primary=primary,panels=results,eligibility=eligibility,selected=winner))
    print('selected',winner,sha(RESULT))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--grade',help='Digest of the completed prediction release')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.grade:
        grade(args.grade)
    else:
        emit()
