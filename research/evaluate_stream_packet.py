"""Cross-document evidence location on authentic packets and paired readings."""
from collections import defaultdict, Counter
from functools import lru_cache
import argparse
import gzip
import os
import resource
import time

import numpy as np
import orjson
import torch

from radial.stream_structure import Structure, geometry
from radial.stream_codec import StreamCodec
from radial.stream_focus import STEP, SPAN, describe, select, extract
from research.stream_focus_data import ASSETS, PUB, read, write, sha
from research.stream_packet_data import BASE, PUBDIR, dataset, SOURCES
from research.train_stream_packet import FIT, WEIGHTS, authenticated
from research import evaluate_stream_structure as prior

SEED = 24666
DRAWS = 10000
FROZEN = PUBDIR/'windows.json'
PRIVATE = BASE/'windows.jsonl.gz'
RESULT = PUBDIR/'result.json'
NEW = ('packet','exchanged')
ARMS = NEW + ('first','idf','original','structure')
RAW = prior.FILES.parent/'windows.jsonl.gz'


def roster():
    for label, rows in prior.original_panels():
        yield label, rows
    yield 'packets', list(prior.packets())
    yield 'web', list(dataset('held'))
    yield 'halves', list(dataset('held-pairs'))


def queries(label, rows):
    if label == 'halves':
        for i, r in enumerate(rows):
            peer = rows[i ^ 1]
            assert peer['page']==r['page'] and r['index']==i%2 and r['question']!=peer['question']
            yield peer
    else:
        yield from prior.donors([(r,r['group']) for r in rows])


def dependencies(pin):
    if not pin or pin != sha(FIT):
        raise ValueError('Wrong terminal fit')
    model = read(FIT)
    assert authenticated()==model['inputs'] and model['export']['sha256']==sha(WEIGHTS)
    assert read(prior.WINDOWS)['ledger']==sha(prior.OUTPUTS) and read(PUB/'windows.json')['raw']==sha(RAW)
    assert read(prior.WINDOWS)['inputs']==prior.evidence()
    return {str(p):sha(p) for p in (FIT, WEIGHTS, SOURCES, prior.WINDOWS,
            PUB/'windows.json', 'research/evaluate_stream_packet.py')}


def posterior(scores, n, cut):
    """Split each block uniformly over its actual token width, in log space."""
    if not 0 < cut < n or len(scores)!=(n+STEP-1)//STEP or not np.isfinite(scores).all():
        raise ValueError('Invalid evidence or boundary')
    starts = np.arange(0, n, STEP)
    ends = np.minimum(starts + STEP, n)
    width = ends-starts
    left = np.clip(cut-starts, 0, width)
    z = np.asarray(scores, dtype='f8')
    def total(overlap):
        take = overlap>0
        return float(np.logaddexp.reduce(z[take]+np.log(overlap[take]/width[take])))
    norm = np.logaddexp.reduce(z)
    return [float(total(portion)-norm) for portion in (left,width-left)]


def two_way(codec, net, stream, q, offset):
    """One reading, with two independent summaries of the same logits."""
    features = geometry(stream, describe(stream,q),q)
    z = net(torch.from_numpy(features)).numpy()
    n = len(stream.ids)
    start, prob = select(z, n, SPAN)
    free = extract(codec,stream,start,SPAN,'structure',prob)
    # Divide the three newlines after the first one. Split a crossing token
    # once, by its leading character. Neither label nor answer is needed.
    cut = sum(a < offset+1 for a,_ in stream.spans)
    return free, dict(n=n,cut=cut,logits=z.tolist(),regions=posterior(z,n,cut))


@torch.inference_mode()
def emit(pin):
    if FROZEN.exists() or PRIVATE.exists():
        raise FileExistsError(FROZEN)
    started = time.monotonic()
    deps = dependencies(pin)
    codec = StreamCodec.load(ASSETS/'bytes.json')
    project = lru_cache(maxsize=32)(codec.project)
    lex, struct = prior.load_models(None)
    packet = Structure.load(WEIGHTS,read(FIT)['export']['sha256'])
    rows_seen = Counter()
    tmp = PRIVATE.with_suffix('.partial')
    with tmp.open('wb') as fp, gzip.GzipFile('',mode='wb',fileobj=fp,mtime=0) as out:
        for label, rows in roster():
            for i, (r, other) in enumerate(zip(rows,queries(label,rows),strict=True)):
                stream = project(r['text'])
                assert r['n']==len(stream.ids)>SPAN
                obj = dict(id=r['id'], panel=label, page=r['page'], donor=other['id'], windows={})
                arms = ARMS if label=='web' else NEW
                k = i%len(arms)
                for a in arms[k:]+arms[:k]:
                    q = other['question'] if a=='exchanged' else r['question']
                    t = time.perf_counter()
                    if a in NEW:
                        w = packet.locate(codec,stream,q)
                    elif a=='structure':
                        w = struct.locate(codec,stream,q)
                    else:
                        w = lex.locate(codec,stream,q,method='learned' if a=='original' else a)
                    obj['windows'][a] = prior.record(w,time.perf_counter()-t)
                    if label=='halves' and a=='packet':
                        match, obj['split'] = two_way(codec,packet,stream,q,r['split_at'])
                        assert match==w
                out.write(orjson.dumps(obj)+b'\n')
                rows_seen[label] += 1
                if (i+1)%256==0 or i+1==len(rows):
                    print(label,i+1,round(time.monotonic()-started,2),flush=True)
    assert dependencies(pin)==deps
    tmp.replace(PRIVATE)
    write(FROZEN, dict(inputs=deps,fit=pin,records=dict(rows_seen),ledger=sha(PRIVATE),
                      seconds=time.monotonic()-started,peak_kib=resource.getrusage(0).ru_maxrss,
                      run=os.environ.get('INVOCATION_ID')))
    print('terminal',sha(FROZEN),flush=True)


def paired(values):
    """Columns are repeated measures, each row a sampling unit."""
    x=np.asarray(values,dtype='f8')
    rng=np.random.default_rng(SEED)
    means=np.vstack([x[rng.integers(len(x),size=(125,len(x)))].mean(1) for _ in range(DRAWS//125)])
    return np.quantile(means,[.025,.975],axis=0).T.tolist()


def summarize(items):
    first=items[0][1]
    labels=tuple(['packet']+sorted(set(first)-{'packet'}))
    ids={}
    g=np.array([ids.setdefault(v,len(ids)) for v,_ in items])
    exact=np.asarray([[values[a][0] for a in labels] for _,values in items],dtype='f8')
    macro=np.stack([np.bincount(g,weights=col)/np.bincount(g) for col in exact.T],axis=1)
    arms={}
    for j,a in enumerate(labels):
        latency=np.array([v[a][2] for _,v in items])
        arms[a]=dict(hit=int(exact[:,j].sum()),macro=float(macro[:,j].mean()),
                     literal=sum(v[a][1] for _,v in items),
                     seconds=np.quantile(latency,[.5,.9,.99]).tolist())
    delta=macro[:,0:1]-macro[:,1:]
    raw=exact[:,0:1]-exact[:,1:]
    intervals=paired(delta)
    comparisons={a:dict(mean=float(delta[:,j].mean()),interval=intervals[j],
            gain=int((raw[:,j]>0).sum()),loss=int((raw[:,j]<0).sum()))
                 for j,a in enumerate(labels[1:])}
    return dict(n=len(items),groups=len(ids),scores=arms,comparisons=comparisons)


def assignments(pairs):
    mat=np.asarray(pairs,dtype='f8').reshape(-1,2,2)
    assert np.allclose(np.exp(mat).sum(2),1)
    margin=(mat[:,0,0]-mat[:,0,1])+(mat[:,1,1]-mat[:,1,0])
    # Identical scores, or a complete equal-product assignment, stay tied.
    value=np.sign(margin)/2+.5
    both=(mat[:,0,0]>mat[:,0,1]) & (mat[:,1,1]>mat[:,1,0])
    return dict(n=len(mat),correct=int((margin>0).sum()),tied=int((margin==0).sum()),
                wrong=int((margin<0).sum()),mean=float(value.mean()),interval=paired(value[:,None])[0],
                independent_both=int(both.sum()),left=int((mat[:,0,0]>mat[:,0,1]).sum()),
                right=int((mat[:,1,1]>mat[:,1,0]).sum()))


def decision(d, a):
    def time_ok(row):
        return row['scores']['packet']['seconds'][0]<.2
    gates={}
    for label in ('en','official','packets'):
        row=d[label]
        c=row['comparisons']
        gates[label]=dict(first=c['first']['mean']>=0,structure=c['structure']['mean']>=-.02,
                           time=time_ok(row))
    row=d['web']
    c=row['comparisons']
    gates['web']=dict(size=row['n']==row['groups']==2048,time=time_ok(row),
        first=c['first']['interval'][0]>0,question=c['exchanged']['interval'][0]>0,
        structure=c['structure']['mean']>=-.02,idf=c['idf']['mean']>=-.02,
        original=c['original']['mean']>=-.02)
    row=d['halves']
    gates['halves']=dict(size=a['n']>=128,time=time_ok(row),assignment=a['interval'][0]>.5,
        both=a['independent_both']*2>a['n'],question=row['comparisons']['exchanged']['interval'][0]>0)
    return gates, all(all(m.values()) for m in gates.values())


def historical(saved, baseline, label, r, other):
    z=orjson.loads(next(saved))
    assert (z['id'],z['panel'],z['donor'])==(r['id'],label,other['id'])
    if label=='packets':
        return {a:z['windows'][a] for a in ARMS[2:]}
    b=orjson.loads(next(baseline))
    assert (b['id'],b['donor'])==(r['id'],other['id'])
    v=b['windows']
    return dict(first=v['first'],idf=v['idf'],original=v['learned'],structure=z['windows']['structure'])


def grade(pin):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    start=time.monotonic()
    receipt=read(FROZEN)
    assert sha(FROZEN)==pin and receipt['ledger']==sha(PRIVATE)
    assert receipt['inputs']==dependencies(receipt['fit'])
    codec=StreamCodec.load(ASSETS/'bytes.json')
    totals=Counter()
    panels=defaultdict(list)
    pairs=[]
    with gzip.open(prior.OUTPUTS) as saved, gzip.open(RAW) as baseline, gzip.open(PRIVATE) as out:
        for _ in range(8192):
            assert orjson.loads(next(saved))['fold'] is not None
        for label,rows in roster():
            for i,(r,other) in enumerate(zip(rows,queries(label,rows),strict=True)):
                item=orjson.loads(next(out))
                assert (item['id'],item['page'],item['panel'],item['donor'])==(
                        r['id'],r['page'],label,other['id'])
                totals[label]+=1
                windows=item['windows']
                if label not in ('web','halves'):
                    windows.update(historical(saved,baseline,label,r,other))
                group=r['group']
                expected=ARMS
                if label=='halves':
                    expected=NEW
                    group=r['page']
                    prev=orjson.loads(orjson.dumps(item))
                    if i%2:
                        def info(x): return {k:x[k] for k in ('sha','start','stop','n')}
                        for a,b in zip(NEW,reversed(NEW)):
                            assert info(mate['windows'][a])==info(prev['windows'][b])
                    else:
                        mate=prev
                    split=item['split']
                    assert posterior(split['logits'],split['n'],split['cut'])==split['regions']
                    assert r['index']==i%2
                    pairs.append(split['regions'])
                assert set(windows)==set(expected)
                answers={}
                x,y=r['start'],r['stop']
                assert r['text'][x:y]==r['answer']!=''
                for name,w in windows.items():
                    a,b=w['start'],w['stop']
                    text=r['text'][a:b]
                    assert 0<=a<b<=len(r['text']) and prior.fingerprint(text)==w['sha']
                    assert 0<len(codec.encode(text))==w['n']<=SPAN and w['seconds']>=0
                    answers[name]=(int(a<=x and y<=b),int(r['answer'] in text),w['seconds'])
                panels[label].append((group,answers))
                if label=='web':
                    panels[label+'-'+r['tag']].append((group,answers))
        assert not out.read() and not baseline.read() and not saved.read()
    assert dict(totals)==receipt['records']
    stats={k:summarize(v) for k,v in panels.items()}
    old=read(prior.REPORT)['panels']
    assert all(old[k]['scores'][a]['hit']==stats[k]['scores'][a]['hit']
               for k in ('en','zh','official','packets') for a in ARMS[2:])
    choice=assignments(pairs)
    checks,deploy=decision(stats,choice)
    write(RESULT,dict(seed=SEED,draws=DRAWS,seal=pin,panels=stats,assignments=choice,
                      checks=checks,deploy=deploy,seconds=time.monotonic()-start,
                      run=os.environ.get('INVOCATION_ID'),peak_kib=resource.getrusage(0).ru_maxrss))
    for name,s in stats.items():
        print(name,{k:v['hit'] for k,v in s['scores'].items()},flush=True)
    print(choice,checks,deploy,sha(RESULT),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['emit','grade'])
    parser.add_argument('pin')
    args=parser.parse_args()
    torch.set_num_threads(1)
    (emit if args.stage=='emit' else grade)(args.pin)
