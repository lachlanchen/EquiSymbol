"""Authenticated long-context material with two distinct question bindings."""
from collections import Counter
import gzip
import hashlib
import os
from pathlib import Path
import resource
import time
from zipfile import ZipFile

import numpy as np
import orjson

from radial.stream_focus import extract
from research.stream_focus_data import (Enrol,LOCAL,PUB,REPORT,PARTS,EVIDENCE,BAIDU,corpus,
             key,choose,norm,clean,read,sha,write,check,original,separate,replay,hashed)
from research.stream_focus_external import EXTERNAL,official
from research.stream_layout_panel import SOURCE,packets,normalized

PLAN=EVIDENCE/'packet-focus-plan.md'
PUBDIR=PUB/'bindings'
BASE=LOCAL/'bindings'
SOURCES=PUBDIR/'samples.json'
STATUS=PUB/'structure/result.json'
NSTORE=2048
NFIT=8192


def dataset(part):
    rec=read(SOURCES)
    filename=part+'.jsonl.gz'
    path=BASE/filename
    if sha(path)!=rec['ledgers'][filename]:
        raise ValueError('Changed sample bank')
    with gzip.open(path) as f:
        yield from map(orjson.loads,f)


def prior():
    banned=set()
    docs=set()
    paragraphs=set()
    def insert(r,multi):
        if r['lang']!='zh':
            return
        banned.add(r['qhash'])
        docs.add(normalized(r['text']))
        if multi:
            docs.update(normalized(s) for s in r['text'].split('\n\n\n') if s.strip())
        paragraphs.update(normalized(s) for s in r['text'].split('\n\n') if s.strip())
    for part in PARTS:
        for r in corpus(part):
            insert(r,False)
    for r in official():
        insert(r,False)
    for r in packets():
        insert(r,True)
    return banned,docs,paragraphs


def screen():
    blocked,old,earlier=prior()
    assert read(STATUS)['deploy'] is False
    study=Enrol()
    counts=Counter()
    assert sha(BAIDU)==read(EXTERNAL)['archive']
    tic=time.monotonic()
    with ZipFile(BAIDU) as f:
        for tag in ('search','zhidao'):
            with f.open('raw/trainset/'+tag+'.train.json') as fp:
                for i,line in enumerate(fp):
                    counts[tag+'/read']+=1
                    if (i+1)%20000==0:
                        print(tag,i+1,len(study.rows),round(time.monotonic()-tic,1),flush=True)
                    row=orjson.loads(line)
                    fam=normalized(clean(row.get('question')))
                    if fam.hex() in blocked or fam not in study.chinese:
                        continue
                    choice=choose(row)
                    if not choice or not choice[-1]:
                        continue
                    address,pas,q,a,_=choice
                    original_row=study.sources.get(key((tag,address)))
                    if original_row is None or original_row[0]!='fit':
                        continue
                    code=key(address)
                    operator=original if code[0]<142 else separate
                    replay(study.codec,original_row,fam,operator(pas,q,a,'zh',code[1]))
                    counts[tag+'/short_replayed']+=1
                    _,d,p,_=address
                    all_paras=[[clean(s) for s in b['paragraphs']] for b in row['documents']]
                    assert all_paras[d][p]==pas
                    pages=['\n\n'.join(x) for x in all_paras]
                    if sum(bool(doc.strip()) for doc in pages)<2:
                        counts[tag+'/too_few_docs']+=1
                        continue
                    doc_ids=sorted({normalized(page).hex() for page in pages if page.strip()})
                    if any(bytes.fromhex(x) in old for x in doc_ids) or normalized(pas) in earlier:
                        counts[tag+'/overlap']+=1
                        continue
                    begin=sum(len(s)+3 for s in pages[:d])
                    local=sum(len(s)+2 for s in all_paras[d][:p])+pas.index(a)
                    text='\n\n\n'.join(pages)
                    previous=len(study.rows)
                    study.admit(tag,'packet-fit',('native-web',tag,address),fam.hex(),text,begin+local,q,a)
                    if previous!=len(study.rows):
                        rec=study.rows[-1]
                        rec.update(evidence=normalized(pas).hex(),article=[begin,begin+len(pages[d])],
                                   document_ids=doc_ids,short_episode=key((tag,address)).hex())
    return study.codec,study.rows,counts+study.count


def fields(r):
    return {(k,r[k]) for k in ('group','page','qhash','evidence')}|{('document',i) for i in r['document_ids']}


def reserve(rows):
    unique={}
    for r in sorted(rows,key=lambda x:x['id']):
        unique.setdefault(r['qhash'],r)
    ordered=sorted(unique.values(),key=lambda r:hashed(['binding-order',r['id']]))
    # Whole questions remain together. Avoid repeated article evidence across
    # the two cohorts, including a page used as somebody else's distractor.
    held=ordered[:NSTORE]
    forbidden={item for r in held for item in fields(r)}
    fit=[]
    for r in ordered[NSTORE:]:
        if not fields(r).isdisjoint(forbidden):
            continue
        fit.append(r)
        if len(fit)==NFIT:
            break
    if len(held)<NSTORE or not fit:
        raise ValueError('Insufficient independent question packets')
    assert not (forbidden&{x for r in fit for x in fields(r)})
    for r in held:
        r['part']='held'
    print('reserved',len(unique),len(fit),len(held),flush=True)
    return {'held':held,'supplement':fit}


def half(codec,r):
    a,b=r['article']
    stream=codec.project(r['text'][a:b])
    if len(stream.ids)<448:
        return
    offset,stop=r['start']-a,r['stop']-a
    assert stream.text[offset:stop]==r['answer']
    first=next(i for i,(u,v) in enumerate(stream.spans) if v>offset)
    last=max(i for i,(u,v) in enumerate(stream.spans) if u<stop)
    low=max(0,last+1-512)
    high=min(first,max(0,len(stream.ids)-512))
    positions=np.arange(low,high+1)
    rng=np.random.default_rng(int(r['id'],16))
    for pos in rng.permutation(positions):
        chunk=extract(codec,stream,int(pos),512,'sample')
        if chunk.start<=offset and chunk.stop>=stop:
            return dict(text=chunk.text,start=offset-chunk.start,stop=stop-chunk.start,
                        address=[a+chunk.start,a+chunk.stop],n=chunk.tokens)


def pairs(codec,rows):
    halves=[]
    for r in rows:
        h=half(codec,r)
        if h:
            halves.append((r,h))
    paired=[]
    count=Counter(eligible=len(halves))
    for i in range(0,len(halves)-1,2):
        couple=halves[i:i+2]
        if any(norm(x[key]) in norm(other['text']) for (x,_),(_,other) in zip(couple,couple[::-1])
               for key in ('answer','question')):
            count['shared']+=1
            continue
        rng=np.random.default_rng(int(hashed([r['id'] for r,h in couple]),16))
        if int(rng.integers(2)):
            couple.reverse()
        text='\n\n\n'.join(h['text'] for r,h in couple)
        boundary=len(couple[0][1]['text'])
        address=key(text).hex()
        length=len(codec.encode(text))
        assert 896<=length+6<=1040
        for j,(r,h) in enumerate(couple):
            prefix=0 if j==0 else boundary+3
            q=r['question']
            out=dict(r,id=hashed([r['id'],address]),source_id=r['id'],page=address,
                     text=text,n=length,start=prefix+h['start'],stop=prefix+h['stop'],
                     index=j,original_window=h['address'],split_at=boundary)
            assert text[out['start']:out['stop']]==out['answer']
            assert norm(q) not in norm(couple[1-j][1]['text'])
            paired.append(out)
    assert len({v['page'] for v in paired})*2==len(paired)
    return paired,dict(count,sheets=len(paired)//2)


def main():
    if SOURCES.exists():
        raise FileExistsError(SOURCES)
    start=time.monotonic()
    BASE.mkdir(parents=True,exist_ok=True)
    codec,raw,counts=screen()
    cases=reserve(raw)
    del raw
    stats=check(cases)
    extra={}
    for part in ('held','supplement'):
        cases[part+'-pairs'],extra[part]=pairs(codec,cases[part])
        print(part,extra[part],flush=True)
    assert not set(r['page'] for r in cases['held-pairs'])&set(r['page'] for r in cases['supplement-pairs'])
    hashes={}
    for label,rows in cases.items():
        path=BASE/(label+'.jsonl.gz')
        with gzip.GzipFile(str(path),mode='wb',compresslevel=4,mtime=0) as f:
            for r in rows:
                f.write(orjson.dumps(r)+b'\n')
        hashes[path.name]=sha(path)
    deps=[PLAN,SOURCE,EXTERNAL,REPORT,STATUS,'research/stream_packet_data.py','research/stream_focus_data.py',
          'research/stream_layout_panel.py','research/stream_reading.py','radial/stream_focus.py']
    write(SOURCES,dict(ledgers=hashes,single=stats,paired=extra,counts=counts,archive=sha(BAIDU),
        inputs={str(p):sha(p) for p in deps},seconds=time.monotonic()-start,peak_kib=resource.getrusage(0).ru_maxrss,
        run=os.getenv('INVOCATION_ID')))
    print('sealed',sha(SOURCES),flush=True)


if __name__=='__main__':
    main()
