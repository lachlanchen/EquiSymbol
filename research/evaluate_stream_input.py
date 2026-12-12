"""Serial one-core passes over the locked image layer. No answer generator."""
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import os
import resource
import time

import cv2
import numpy as np
import orjson
import torch

from radial.glyph_steady import SteadyCamera
from radial.glyph_light import Camera
from radial.glyph_sign import PRINT
from research.stream_roll import load,run as roll
from research.check_stream_roll import contrast,read_branch
from research.stream_series import (compress,groups,ORIGINS,score,reduction,paired,restore)
from research.stream_heritage import TARGET,EVIDENCE,read,write,roster,sha,hashed,original
from research.stream_forms import collect,PUBLIC as FORMS
from research.stream_page_dev import run as pages
from research.check_stream_script import HISTORY,degrade
from research.lock_stream_input import LOCK,OUTPUT,check


def source_images():
    with (TARGET/'test.bits').open('rb') as handle:
        for i,r in enumerate(roster('test')):
            yield i,r['source'],r['sha'],original(handle,r)
    for i,r in enumerate(read(TARGET/'test-type.json')):
        p=TARGET/'test-type'/(r['png']+'.png')
        assert sha(p)==r['png']
        yield i,'modern' if r['stage']==PRINT else 'multi',r['png'],p.read_bytes()


def truth():
    for row in roster('test'):
        yield row['sha'],row['source'],row['c']
    for row in read(TARGET/'test-type.json'):
        yield row['png'],'modern' if row['stage']==PRINT else 'multi',row['value']


def short_inputs(net):
    from radial.stream_vision import image_from
    path=TARGET/'optical-held.jsonl.gz'
    if path.exists():
        raise FileExistsError(path)
    seen=set()
    out=[]
    t=time.monotonic()
    for i,tag,digest,source in source_images():
        trials={'clean':source}
        if digest not in seen and (tag not in HISTORY or i%7==0):
            trials['capture']=degrade(image_from(source),digest)
            seen.add(digest)
        row=dict(tag=tag,source=digest,answers={})
        for arm,pic in trials.items():
            start=time.perf_counter()
            obs=net(pic)
            elapsed=time.perf_counter()-start
            assert net({'ids':obs.ids}).text==obs.text
            assert net({'codepoints':list(map(ord,obs.text))}).ids==obs.ids
            row['answers'][arm]=dict(frame=obs.payload(),seconds=elapsed,
                                    image=digest if arm=='clean' else hashed(pic))
        out.append(row)
        if len(out)%1000==0:
            print(len(out),round(time.monotonic()-t,2),flush=True)
    frozen=compress(path,out)
    print('sealed',frozen,flush=True)
    del out
    table=defaultdict(Counter)
    latency=defaultdict(list)
    paired=defaultdict(Counter)
    with gzip.open(path) as f:
        for row,(key,tag,gold) in zip(map(orjson.loads,f),truth(),strict=True):
            assert row['tag']==tag and row['source']==key
            base=tag if tag in HISTORY else 'ordinary'
            labels=(base,'historical') if tag in HISTORY else (tag,base)
            full={}
            for arm,value in row['answers'].items():
                frame=value['frame']
                full[arm]=int(frame['text']==gold)
                single=int(bool(frame.get('sign')))
                series=int(bool(frame.get('signs')))
                assert not (single and series)
                for category in labels:
                    name=arm+'/'+category
                    table[name].update(n=1,exact=full[arm],single=single,series=series,
                                own_sign=single*full[arm],ordinary=1-single-series,
                                empty=int(not frame['text']))
                    latency[name].append(value['seconds'])
            if 'capture' in full:
                for tag in labels:
                    paired[tag].update(n=1,clean=full['clean'],capture=full['capture'],
                        lost=int(full['clean']>full['capture']),gained=int(full['clean']<full['capture']))
    for name,counts in table.items():
        counts.update(median_seconds=float(np.median(latency[name])),
                      p95_seconds=float(np.quantile(latency[name],.95)))
    assert sha(path)==frozen
    print('measured',table['clean/historical'],table['clean/ordinary'],flush=True)
    return dict(ledger=frozen,groups=table,paired=paired)


def sequences(net):
    path=TARGET/'optical-held-series.jsonl.gz'
    if path.exists():
        raise FileExistsError(path)
    prior=restore()
    total=[]
    t=time.monotonic()
    for pic,item in groups('test'):
        a=time.perf_counter()
        obs=net(pic)
        b=time.perf_counter()
        old=prior(pic)
        c=time.perf_counter()
        assert net({'ids':obs.ids}).text==obs.text
        total.append(dict(**item,actual=obs.payload(),baseline=old.payload(),seconds=b-a,previous_seconds=c-b))
        if len(total)%90==0:
            print(len(total),round(time.monotonic()-t,2),flush=True)
    seal=compress(path,total)
    assert sha(path)==seal
    with gzip.open(path) as f:
        rows=list(map(orjson.loads,f))
    for source in ORIGINS:
        subset=[r for r in rows if r['group']==source]
        for row,other in zip(subset,subset[1:]+subset[:1]):
            row['scores']=score(row,other)
    aggregate=reduction(rows)
    print(aggregate,flush=True)
    table={}
    for k in ('group','order','n'):
        table[k]={str(val):reduction([r for r in rows if r[k]==val]) for val in sorted({r[k] for r in rows})}
    return dict(ledger=seal,totals=aggregate,delta=paired(rows),groups=table)


def forms(net,pins,mode):
    collect('testing',mode,net,pins)
    return {'results':sha(FORMS/f'testing-{mode}.json')}


def lines(net,mode):
    roll(net,mode,'test')
    r={'results':sha(EVIDENCE/'roll'/f'test-{mode}.json')}
    if mode=='steady':
        earlier=EVIDENCE/'roll/test-joint.json'
        assert read(OUTPUT/'joint.json')['results']==sha(earlier)
        r['prior']=sha(earlier)
        for branch in ('clean','altered'):
            r[branch]=contrast('test','steady',branch)
            # Ensure the stream used in the score is re-injectable unchanged.
            for row in read_branch('test','steady',branch):
                frame=row['frame']
                assert frame['text']==net({'ids':frame['ids']}).text==row['text']
                assert list(net({'codepoints':frame['codepoints']}).ids)==frame['ids']
    return r


@torch.inference_mode()
def main(arm,pin):
    dest=OUTPUT/(arm+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert pin==sha(LOCK)
    state=check()
    bind={str(LOCK):pin}
    start=time.monotonic()
    if arm=='joint':
        obj=load()
    elif arm=='camera':
        obj=Camera.load(private=TARGET)
    else:
        obj=load(SteadyCamera)
        assert sum(p.numel() for p in obj.parameters())==state['params']
    elapsed=time.monotonic()-start
    if arm in ('joint','steady'):
        info=lines(obj,arm)
    elif arm in ('camera','forms'):
        info=forms(obj,bind,'steady' if arm=='forms' else arm)
    elif arm=='books':
        pages(obj,bind,'steady',part='test')
        info=dict(results=sha(EVIDENCE/'pages-test-steady.json'))
    elif arm=='series':
        info=sequences(obj)
    elif arm=='short':
        info=short_inputs(obj)
    else:
        raise ValueError(arm)
    assert pin==sha(LOCK) and check()==state
    info.update(lock=pin,arm=arm,restore=elapsed,elapsed=time.monotonic()-start,
                peak_kib=resource.getrusage(0).ru_maxrss,run=os.getenv('INVOCATION_ID'))
    write(dest,info)
    print('closed',arm,sha(dest),round(info['elapsed'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['joint','steady','camera','forms','books','series','short'])
    p.add_argument('digest')
    args=p.parse_args()
    main(args.phase,args.digest)
