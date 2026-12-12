"""Recount the locked optical results without restoring a learned predictor."""
from collections import Counter,defaultdict
import gzip
import hashlib
from itertools import zip_longest
import os
from pathlib import Path
import re
import resource
import time

import cv2
import numpy as np
import orjson
from PIL import Image

from radial.stream_codec import StreamCodec
from research.stream_legend import read, write, ASSETS, ROOT, EVIDENCE as PUB, sha
from research.stream_pages import pages
from research.stream_probe import sources
from research.stream_roll import challenge
from research.stream_series import groups, ORIGINS
from research.stream_heritage import TARGET, roster, original
from research.check_stream_script import degrade
from radial.glyph_sign import PRINT

DIR=PUB/'optics'
LOCK=PUB/'optical-lock.json'
CARD=DIR/'recount.json'
LOCK_SHA='fbb2e9f7d7414d94ca16c5a7ec75b3169d54a50eb67dba64419718ef85ef0341'


def lev(a,b):
    """Unit-cost Levenshtein distance by row DP over code points."""
    if a==b:
        return 0
    costs=list(range(len(b)+1))
    for row,s in enumerate(a,1):
        updated=[row]
        for j,t in enumerate(b):
            updated.append(min(costs[j]+int(s!=t),1+costs[j+1],1+updated[-1]))
        costs=updated
    return costs[-1]


def entries(path,pin):
    assert sha(path)==pin
    with gzip.open(path) as f:
        yield from map(orjson.loads,f)


def frame(codec,record):
    transcript=record['text']
    assert record['codepoints']==list(map(ord,transcript))
    # Derive byte-token coverage using UTF-8 byte offsets and bisection.
    ids=codec.encode(transcript)
    assert record['ids']==ids and record['alphabet']==codec.sha
    assert codec.decode(ids)==transcript
    if ids:
        a=np.cumsum([0]+[len(c.encode()) for c in transcript])
        b=np.cumsum([0]+[len(codec.vocabulary[i]) for i in ids])
        cells=np.stack((np.searchsorted(a,b[:-1],side='right')-1,np.searchsorted(a,b[1:])),axis=1)
        assert cells.tolist()==record['spans']
    else:
        assert not record['spans']
    return transcript


def paired(deltas,seed):
    v=np.asarray(deltas)
    rng=np.random.Generator(np.random.PCG64(seed))
    batches=[v[rng.integers(len(v),size=(100,len(v)))].mean(axis=1) for _ in range(100)]
    return np.percentile(np.concatenate(batches),[2.5,97.5]).tolist()


def clean(s):
    return re.sub(r'\s+','',s)


def lines(codec):
    panel=list(sources('test'))
    capture=[]
    for r,pic in panel:
        raw,angle,turns=challenge(r['png'],pic)
        capture.append((hashlib.sha256(raw).hexdigest(),angle,turns))
    before={}
    result={}
    for arm in ('joint','steady'):
        spec=PUB/'roll'/('test-'+arm+'.json')
        record=read(spec)
        outer=read(DIR/(arm+'.json'))
        assert outer['results']==sha(spec) and outer['lock']==LOCK_SHA
        for variant,data in record['data'].items():
            path=ROOT/'roll'/('test-'+arm+'-'+variant+'.jsonl.gz')
            counts=defaultdict(Counter)
            values=[]
            times=[]
            for (raw,_),photo,row in zip(panel,capture,entries(path,data),strict=True):
                assert row['png']==raw['png'] and row['label']==raw['label'] and row['group']==raw['group']
                assert (row['challenge'],row['roll'],row['turns'])==(
                      (raw['png'],0,0) if variant=='clean' else
                      photo if variant=='altered' else (photo[0],0,0))
                given=raw['label']
                answer=frame(codec,row['frame'])
                assert answer==row['text']
                a,b=map(clean,(given,answer))
                hit=int(a==b)
                values.append(hit)
                times.append(row['elapsed'])
                tally=dict(raw=int(answer==given),exact=hit,errors=lev(a,b),characters=len(a),
                     raw_errors=lev(given,answer),raw_len=len(given),examples=1,
                     orientation=int(row['frame']['orientation']['turns']==row['turns']),
                     lines=len(row['frame']['rows']))
                for k in (row['group'],'all'):
                    counts[k].update(tally)
            for k,v in counts.items():
                reported=record['by'][variant]['groups'][k]
                for field in ('raw','exact','examples','orientation','lines'):
                    assert reported[field]==v[field]
                assert reported['cer']==v['errors']/max(1,v['characters'])
                assert reported['cer_raw']==v['raw_errors']/max(1,v['raw_len'])
            v=counts['all']
            assert np.median(times)==record['by'][variant]['groups']['all']['median_seconds']
            result[arm+'/'+variant]=dict(v,median_seconds=float(np.median(times)))
            if arm=='joint':
                before[variant]=values
            else:
                diff=np.array(values)-np.array(before[variant])
                observed=paired(diff,24312)
                assert outer[variant]['interval']==observed
                result[arm+'/'+variant]['interval']=observed
    return result


def located(book,target,found):
    if book.startswith('jin-'):
        return bool(re.search(r'(?<![a-zA-Z])'+re.escape(target)+r'(?![a-zA-Z])',found))
    return clean(target) in clean(found)


def whole_pages(codec):
    path=PUB/'pages-test-steady.json'
    record=read(path)
    assert read(DIR/'books.json')['results']==sha(path)
    assert record['pins'][str(LOCK)]==LOCK_SHA
    physical=defaultdict(list)
    total=Counter()
    for part in ('typeset','original'):
        log=ROOT/('pages-test-steady-'+part+'.jsonl.gz')
        info=record[part]
        timing=[]
        for (meta,image),row in zip(pages('test',part),entries(log,info['raw']),strict=True):
            assert list(image.size)==row['size'] and row['png']==meta['png']
            text=frame(codec,row)
            timing.append(row['seconds'])
            if part=='typeset':
                assert meta['text']==row['label']==text
                total['typeset']+=1
            else:
                assert meta['anchors']==row['anchors'] and meta['book']==row['book']
                physical[row['book']].append(row)
        assert len(timing)==info['pages']
        assert info['p50']==np.quantile(timing,.5) and info['p95']==np.quantile(timing,.95)
    assert total['typeset']==record['typeset']['results']['all']['raw']
    for book,section in physical.items():
        counts=Counter()
        for i,r in enumerate(section):
            counts.update(pages=1,lines=len(r['rows']),anchors=len(r['anchors']))
            other=section[(i+1)%len(section)]
            assert other['png']!=r['png']
            for target in r['anchors']:
                x,y,u,v=target['box']
                limits=(x,.75*y+.25*v,u,.25*y+.75*v)
                for doc,tag in [(r,''),(other,'_exchanged')]:
                    w,h=doc['size']
                    parts=[]
                    for band in doc['rows']:
                        a,b,c,d=band['box']
                        if (c/w>limits[0] and a/w<limits[2]
                                and d/h>=limits[1] and b/h<=limits[3]):
                            parts.append(band['text'])
                    counts['area'+tag]+=int(located(book,target['text'],'\n'.join(parts)))
                    counts['anywhere'+tag]+=int(located(book,target['text'],doc['text']))
        assert dict(counts)==record['original']['results'][book]
        total.update(counts)
    return total


def overlap(x,y):
    intersection=max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))
    # I / (A + B - I) >= 0.5.
    return 3*intersection>=sum((b[2]-b[0])*(b[3]-b[1]) for b in (x,y))


def strips(codec):
    spec=read(DIR/'series.json')
    assert spec['lock']==LOCK_SHA
    held=entries(TARGET/'optical-held-series.jsonl.gz',spec['ledger'])
    records=[]
    groups_by_source=defaultdict(list)
    for (_,meta),row in zip(groups('test'),held,strict=True):
        assert all(orjson.dumps(v,option=orjson.OPT_SERIALIZE_NUMPY)==orjson.dumps(row[k]) for k,v in meta.items())
        frame(codec,row['actual'])
        frame(codec,row['baseline'])
        records.append(row)
        groups_by_source[row['group']].append(row)
    assert set(groups_by_source)==set(ORIGINS)
    fields=('group','n','order')
    stats=defaultdict(Counter)
    deltas=[]
    for group,examples in groups_by_source.items():
        for i,r in enumerate(examples):
            o=r['actual']
            t=o['text']
            u=examples[(i+1)%len(examples)]['actual']['text']
            b=r['baseline']['text']
            g=r['target']
            marks=o.get('signs',[])
            count=sum(overlap(a,m['box']) for a,m in zip(r['boxes'],marks))
            scores=dict(cases=1,n=len(g),actual=int(g==t),previous=int(g==b),changed=int(t!=b),
                 distance=lev(t,g),previous_distance=lev(b,g),exchange=int(g==u),exchange_distance=lev(g,u),
                 attempt=int(len(marks)>0),emitted=len(t),covered=count,
                 right_positions=sum(x==y for x,y in zip(t,g)),localized=int(count==len(g)==len(marks)),
                 correct_axis=int(bool(marks) and (r['order']=='v')==o['orientation']['vertical']))
            r['delta']=scores['actual']-scores['previous']
            for key in ['total',*((k,str(r[k])) for k in fields)]:
                stats[key].update(scores)
    for k,v in stats.items():
        check=spec['totals'] if k=='total' else spec['groups'][k[0]][k[1]]
        assert all(check[f]==n for f,n in v.items())
        assert v['distance']/v['n']==check['cer']
    deltas=[r['delta'] for r in records]
    interval=paired(deltas,24309)
    assert interval==spec['delta']['interval']
    return dict(stats['total'],interval=interval)


def small(codec):
    spec=read(DIR/'short.json')
    assert spec['lock']==LOCK_SHA
    log=entries(TARGET/'optical-held.jsonl.gz',spec['ledger'])
    def records():
        with (TARGET/'test.bits').open('rb') as fh:
            for i,r in enumerate(roster('test')):
                yield i,r['source'],r['c'],r['sha'],original(fh,r)
        for i,r in enumerate(read(TARGET/'test-type.json')):
            path=TARGET/'test-type'/(r['png']+'.png')
            assert sha(path)==r['png']
            with Image.open(path) as pic:
                yield i,'modern' if r['stage']==PRINT else 'multi',r['value'],r['png'],pic
    captures=set()
    scores=defaultdict(Counter)
    paired_out=defaultdict(Counter)
    delays=defaultdict(list)
    tally=Counter()
    for (i,tag,expected,digest,image),r in zip(records(),log,strict=True):
        historical=tag in ORIGINS
        assert digest==r['source'] and tag==r['tag']
        pair=r['answers']
        should=digest not in captures and (not historical or i%7==0)
        assert should==('capture' in pair) and pair['clean']['image']==digest
        if should:
            encoded=degrade(image,digest)
            captures.add(digest)
            assert hashlib.sha256(encoded).hexdigest()==pair['capture']['image']
        for variant,trial in pair.items():
            obs=trial['frame']
            value=frame(codec,obs)
            first=int(bool(obs.get('sign')))
            multiple=int(bool(obs.get('signs')))
            assert first+multiple<=1
            hit=int(value==expected)
            tally[variant]+=1
            for category in (tag,'historical' if historical else 'ordinary'):
                target=variant+'/'+category
                scores[target].update(n=1,exact=hit,single=first,series=multiple,ordinary=1-first-multiple,
                                     own_sign=hit*first,empty=int(not value))
                delays[target].append(trial['seconds'])
        if should:
            a=int(pair['clean']['frame']['text']==expected)
            b=int(pair['capture']['frame']['text']==expected)
            for category in (tag,'historical' if historical else 'ordinary'):
                paired_out[category].update(n=1,clean=a,capture=b,gained=int(b>a),lost=int(b<a))
    assert set(scores)==set(spec['groups']) and paired_out==spec['paired']
    for k,v in scores.items():
        v.update(median_seconds=float(np.median(delays[k])),p95_seconds=float(np.percentile(delays[k],95)))
        assert dict(v)==spec['groups'][k]
    return tally


def main():
    if CARD.exists():
        raise FileExistsError(CARD)
    t=time.monotonic()
    cv2.setNumThreads(1)
    assert sha(LOCK)==LOCK_SHA
    files=[DIR/(k+'.json') for k in ('joint','steady','books','series','short','forms-audit')]
    files.extend([LOCK,Path('research/verify_stream_optics.py'),ASSETS/'bytes.json'])
    bound={str(p):sha(p) for p in files}
    codec=StreamCodec.load(ASSETS/'bytes.json')
    outcome={}
    for name,fn in [('lines',lines),('books',whole_pages),('strips',strips),('signs',small)]:
        outcome[name]=fn(codec)
        print(name,'checked',round(time.monotonic()-t,3),flush=True)
    assert bound=={str(p):sha(p) for p in files}
    write(CARD,dict(inputs=bound,verified=outcome,run=os.environ.get('INVOCATION_ID'),
                    seconds=time.monotonic()-t,peak_kib=resource.getrusage(0).ru_maxrss))
    print('closed',sha(CARD),flush=True)


if __name__=='__main__':
    main()
