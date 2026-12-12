"""Independent, weight-free recount of every positional and packet comparison."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256,blake2b
import gzip
import os
from pathlib import Path
import re
import resource
import time
import unicodedata

import numpy as np
import orjson

from radial.stream_codec import StreamCodec
from research.stream_legend import ASSETS, EVIDENCE, ROOT, read, write, sha

PUBLIC = EVIDENCE/'focus'
DATA = ROOT/'focus'
REPORT = PUBLIC/'bindings/result.json'
OUT = PUBLIC/'bindings/recount.json'
PIN = '3f9f253ae499f9bc096f8e609ea9ef6d09f227180aa7c549f5218a9a59b923ef'
RAW = '07bd06c4d902491921a839766acd5b3d27f3fa72f102e0515d96c67ccdb374c6'


def normalize(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())


def token(s):
    return blake2b(s.encode(),person=b'EqChat-1',digest_size=16).hexdigest()


def ledger(path,h):
    p=DATA/(path+'.jsonl.gz')
    assert sha(p)==h
    with gzip.open(p) as f:
        yield from map(orjson.loads,f)


def paper_folds(examples):
    # Find connected components from a question/page/article incidence graph.
    by_id={}
    kinds=('qhash','page','group')
    index=defaultdict(set)
    for r in examples:
        assert r['id'] not in by_id
        by_id[r['id']]=r
        for k in kinds:
            index[(k,r[k])].add(r['id'])
    mapping={}
    for start in sorted(by_id):
        if start in mapping:
            continue
        pool=[start]
        while pool:
            x=pool.pop()
            if x in mapping:
                assert mapping[x]==start
                continue
            mapping[x]=start
            for k in kinds:
                pool.extend(index.pop((k,by_id[x][k]),()))
    assert not index
    partitions=defaultdict(list)
    for x,r in by_id.items():
        group=mapping[x]
        k=sha256(bytes.fromhex(group)).digest()[-1]%4
        partitions[(r['lang'],k)].append((r,group))
    return partitions


def boot(groups,arr,seed):
    out=np.zeros((len(groups),arr.shape[1]),dtype='f8')
    for j,idx in enumerate(groups.values()):
        out[j]=arr[idx].mean(0)
    rng=np.random.default_rng(seed)
    # Integer multiplicities rather than indexing the outcome array per replicate.
    results=[]
    for _ in range(100):
        which=rng.integers(len(groups),size=(100,len(groups)))
        counts=np.stack([np.bincount(x,minlength=len(groups)) for x in which])
        results.append(counts@out/len(groups))
    return out.mean(0), np.percentile(np.concatenate(results),[2.5,97.5],axis=0).T


def joint(subsets,ref,model,seed):
    assert set(subsets)==set(ref)
    comparisons=0
    for tag,entries in subsets.items():
        data=ref[tag]
        cols=list(data['scores'])
        groups=defaultdict(list)
        rows=[]
        for idx,(g,scores) in enumerate(entries):
            groups[g].append(idx)
            assert set(scores)==set(cols)
            rows.append([scores[k] for k in cols])
        assert (len(rows),len(groups))==(data['n'],data['groups'])
        x=np.array(rows,dtype='f8')
        for j,k in enumerate(cols):
            metric=data['scores'][k]
            assert tuple(x[:,j,:2].sum(axis=0))==(metric['hit'],metric['literal'])
            t=x[:,j,2]
            if 'seconds' in metric:
                assert np.allclose(np.percentile(t,[50,90,99]),metric['seconds'],rtol=0,atol=1e-15)
            elif metric.get('median_seconds') is not None:
                assert np.nanmedian(t)==metric['median_seconds']
        win=x[:,cols.index(model),0:1]-x[:,:,0]
        mean,interval=boot(groups,win,seed)
        for j,k in enumerate(cols):
            if k==model:
                continue
            refk=data['comparisons'][k]
            assert abs(refk['mean']-mean[j])<1e-14
            assert np.allclose(refk['interval'],interval[j],rtol=0,atol=1e-13)
            assert ((win[:,j]>0).sum(),(win[:,j]<0).sum())==(refk['gain'],refk['loss'])
            comparisons+=1
    return comparisons


def score(encode,r,windows):
    a,b=r['start'],r['stop']
    assert r['text'][a:b]==r['answer']!=''
    lookup={}
    for k,w in windows.items():
        i,j=w['start'],w['stop']
        found=r['text'][i:j]
        assert 0<=i<j<=len(r['text'])
        assert sha256(found.encode()).hexdigest()==w['sha']
        assert 0<encode(found)==w['n']<=640
        lookup[k]=[int(a>=i and j>=b), int(r['answer'] in found), w['seconds']]
    return lookup


def bind(doc,ledger,name,peer):
    assert (doc['id'],doc['page'],name,peer['id'])==(
        ledger['id'],ledger['page'],ledger['panel'],ledger['donor'])


def old_cases(encode):
    a=read(PUBLIC/'structure/result.json')
    old=read(PUBLIC/'structure/windows.json')
    assert sha(PUBLIC/'structure/windows.json')==a['freeze']
    output=ledger('structure/excerpts',old['ledger'])
    baseline=ledger('windows',read(PUBLIC/'windows.json')['raw'])
    digest=read(PUBLIC/'sources.json')['packed']
    fit=list(ledger('fit',digest['fit']))
    prior=paper_folds(fit)
    held=list(ledger('assessment',digest['assessment']))
    panels=[(f'cross-{lang}',k,prior[lang,k]) for lang in ('en','zh') for k in range(4)]
    panels.extend((lang,None,[(r,r['group']) for r in held if r['lang']==lang]) for lang in ('en','zh'))
    for name,data in [('official',ledger('official',read(PUBLIC/'official.json')['packed'])),
                      ('packets',ledger('structure/packets',read(PUBLIC/'structure/sources.json')['packets']))]:
        panels.append((name,None,[(r,r['group']) for r in data]))
    records=defaultdict(list)
    previous={}
    prior_q=set()
    total=Counter()
    for name,k,items in panels:
        for i,(r,g) in enumerate(items):
            j=(i+1)%len(items)
            while items[j][0]['qhash']==r['qhash']:
                j=(j+1)%len(items)
            peer=items[j][0]
            idx=next(output)
            bind(r,idx,name,peer)
            assert (g,k)==(idx['group'],idx['fold'])
            w=dict(idx['windows'])
            if k is None:
                if name!='packets':
                    other=next(baseline)
                    bind(r,other,name,peer)
                    t=other['windows']
                    w.update(first=t['first'],last=t['last'],original=t['learned'],idf=t['idf'])
                previous[name,r['id']]=(r,peer['id'],{a:w[a] for a in ('first','original','idf','structure')})
            values=score(encode,r,w)
            records[name].append((g,values))
            if r['lang']=='zh':
                records[name+'-'+r['tag']].append((g,values))
                prior_q.add(r['qhash'])
            if k is not None:
                records[name+'-fold'+str(k)].append((g,values))
            total.update(questions=1,windows=len(w))
    assert not list(baseline) and not list(output)
    assert total==a['totals']
    intervals=joint(records,a['panels'],'structure',24652)
    return previous,prior_q,dict(total,contrasts=intervals)


def unit_values(example,stream,z):
    # Distribute mass across the individual symbols instead of integrating a histogram.
    scores=np.array(z['logits'],dtype=np.longdouble)
    n=len(stream.ids)
    cut=next(i for i,(offset,_) in enumerate(stream.spans) if offset>example['split_at'])
    assert (n,cut)==(z['n'],z['cut'])
    edges=np.arange(n)//64
    sizes=np.bincount(edges)
    weight=np.exp(scores[edges]-scores.max())/sizes[edges]
    v=[float(np.log(part.sum()/weight.sum())) for part in (weight[:cut],weight[cut:])]
    assert np.allclose(v,z['regions'],atol=1e-12,rtol=0)
    return v


def shared_bigrams(a,b):
    def grams(s):
        v=normalize(s)
        return {v[i:i+2] for i in range(len(v)-1)}
    return len(grams(a)&grams(b))


def verify():
    start=time.monotonic()
    assert sha(REPORT)==PIN and sha(PUBLIC/'bindings/windows.json')==RAW
    report=read(REPORT)
    seal=read(PUBLIC/'bindings/windows.json')
    assert report['seal']==RAW
    for source,digest in seal['inputs'].items():
        assert sha(source)==digest
    selection=read(PUBLIC/'bindings/samples.json')
    def rows(name):
        return ledger('bindings/'+name,selection['ledgers'][name+'.jsonl.gz'])
    codec=StreamCodec.load(ASSETS/'bytes.json')
    encode=lru_cache(maxsize=128)(lambda text:len(codec.encode(text)))
    prior,old_q,audit=old_cases(encode)
    print('prior',audit,round(time.monotonic()-start,2),flush=True)
    held=list(rows('held'))
    half=list(rows('held-pairs'))
    books={r['id']:r for r in held}
    assert len(books)==2048
    def ids(r):
        assert token(r['text'])==r['page']
        assert token(normalize(r['question']))==r['qhash']
        return {(i,r[i]) for i in ('qhash','page','group','evidence')}|{('doc',x) for x in r['document_ids']}
    hold=set().union(*(ids(r) for r in held))
    assert not old_q.intersection(r['qhash'] for r in held)
    for r in rows('supplement'):
        assert ids(r).isdisjoint(hold)
    totals=Counter()
    records=defaultdict(list)
    margins=[]
    details=Counter()
    with gzip.open(DATA/'bindings/windows.jsonl.gz') as f:
        assert sha(DATA/'bindings/windows.jsonl.gz')==seal['ledger']
        for record in map(orjson.loads,f):
            label=record['panel']
            if label in ('halves','web'):
                group=half if label=='halves' else held
                i=totals[label]
                r=group[i]
                mate=group[i^1] if label=='halves' else group[(i+1)%len(group)]
                peer=mate['id']
                archive={}
            else:
                r,peer,archive=prior.pop((label,record['id']))
            totals[label]+=1
            bind(r,record,label,{'id':peer})
            values=score(encode,r,{**record['windows'],**archive})
            owner=r['group']
            if label=='web':
                records[label+'-'+r['tag']].append((owner,values))
                assert peer!=record['id']
                if normalize(r['question']) not in normalize(r['text']):
                    details.update(web_query_absent=1,web_hit=values['packet'][0],
                                   web_wrong_query_hit=values['exchanged'][0],web_first_hit=values['first'][0])
            if label=='halves':
                owner=r['page']
                assert r['text']==mate['text'] and r['question']!=mate['question']
                assert r['index']==i%2
                src=books[r['source_id']]
                left,right=src['article']
                x,y=r['original_window']
                assert left<=x<y<=right
                question=normalize(r['question'])
                parts=(r['text'][:r['split_at']],r['text'][r['split_at']+3:])
                mine,theirs=parts[i%2],parts[1-i%2]
                assert mine==src['text'][x:y] and src['question']==r['question']
                assert src['answer'] in mine and normalize(src['answer']) not in normalize(theirs)
                assert question not in normalize(theirs)
                full=question in normalize(mine)
                v=unit_values(r,codec.project(r['text']),record['split'])
                advantage=(v[i%2]-v[1-i%2])
                lexical=shared_bigrams(r['question'],mine)-shared_bigrams(r['question'],theirs)
                details.update(full_query_in_correct_side=int(full),
                    independent_correct_without_literal_query=int(not full and advantage>0),
                    bigrams_right=int(lexical>0),bigrams_tie=int(lexical==0),bigrams_wrong=int(lexical<0))
                if i%2==0:
                    earlier=(advantage,lexical,full)
                else:
                    sign=advantage+earlier[0]
                    margins.append(sign)
                    details.update(bigram_pairs_positive=int(earlier[1]+lexical>0),
                         bigram_pairs_tied=int(earlier[1]+lexical==0),
                         neither_query_written=int(not full and not earlier[2]),
                         both_right_when_neither_written=int(not full and not earlier[2]
                                                 and min(earlier[0],advantage)>0))
            records[label].append((owner,values))
    assert not prior and totals==seal['records']
    n=joint(records,report['panels'],'packet',24666)
    actual=report['assignments']
    signs=np.sign(margins)
    assert (len(signs),sum(signs>0),sum(signs==0),sum(signs<0))==(
        actual['n'],actual['correct'],actual['tied'],actual['wrong'])
    assert actual['independent_both']==sum(
        unit_values(r,codec.project(r['text']),y['split'])[j%2]>
        unit_values(r,codec.project(r['text']),y['split'])[1-j%2] and last_correct
        for j,r,y,last_correct in right_pairs(codec,half))
    groups={i:[i] for i in range(len(signs))}
    _,ci=boot(groups,((signs+1)/2)[:,None],24666)
    assert np.array_equal(ci[0],actual['interval'])
    count=sum(len(v) for name in totals for _,v in records[name])
    return dict(old=audit,current=dict(positions=count,rows=sum(totals.values()),contrasts=n,
        assigned=len(signs),minimum_correct_minus_swapped_log=float(min(margins))),
        exploratory=dict(details),result=PIN,windows=RAW,verifier=sha(__file__),
        seconds=time.monotonic()-start,peak_kib=resource.getrusage(0).ru_maxrss,
        run=os.getenv('INVOCATION_ID'))


def right_pairs(codec,half):
    with gzip.open(DATA/'bindings/windows.jsonl.gz') as data:
        pairs=[v for v in map(orjson.loads,data) if v['panel']=='halves']
    assert len(pairs)==len(half)
    for i in range(0,len(pairs),2):
        p=unit_values(half[i],codec.project(half[i]['text']),pairs[i]['split'])
        yield i+1,half[i+1],pairs[i+1],p[0]>p[1]


if __name__=='__main__':
    if OUT.exists():
        raise FileExistsError(OUT)
    answer=verify()
    write(OUT,answer)
    print(sha(OUT),answer)
