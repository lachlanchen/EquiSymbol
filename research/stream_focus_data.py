"""Bind long inputs to admitted short-answer episodes. Keep all source content local."""
from collections import Counter,defaultdict
from hashlib import sha256
import gzip
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import orjson

from radial.stream_codec import StreamCodec,START
from radial.stream_dialogue import Turn,encode_turn
from research.stream_episodes import RELEASE,rows,table,symbols
from research.stream_reading import BAIDU,choose,separate,original,source_file,clean,norm,key,HAZARD
from research.stream_turns import Screening
from research.stream_legend import ROOT,EVIDENCE,ASSETS,sha,read,write


PLAN=EVIDENCE/'focus-plan.md'
LOCAL=ROOT/'focus'
PUB=EVIDENCE/'focus'
REPORT=PUB/'sources.json'
PARTS=('fit','internal','assessment')
LINKS=('spans/squad-doc','passage/dureader-zhidao','passage/dureader-search')


def hashed(value):
    return sha256(orjson.dumps(value)).hexdigest()


def episodes():
    report=read(RELEASE)
    db={}
    seen=set()
    for split in ('dev','fit'):
        index=rows(split,report)
        for i,src in enumerate(report['sources']):
            if src['task'] not in LINKS:
                continue
            for f,h in src['files'].items():
                assert sha(f)==h
            records=table(src)
            data=symbols(src)
            region=index[index['file']==i]
            for n in region['row'].tolist():
                item=records[n]
                code=bytes(item['source'])
                assert code not in db
                offset=int(item['offset'])
                db[code]=(split,bytes(item['family']),data[offset:offset+int(item['n'])])
                if src['task'].startswith('passage/'):
                    seen.add(bytes(item['family']))
    return db,seen


def replay(codec,record,family,turns):
    assert family==record[1]
    seq=[START]
    for t in turns:
        seq.extend(encode_turn(codec,t,flags=True))
    if seq!=record[2].tolist():
        raise ValueError('Rebuilt QA differs from the original packed episode')


class Enrol:
    def __init__(self):
        self.codec=StreamCodec.load(ASSETS/'bytes.json')
        self.filter=Screening()
        self.sources,self.chinese=episodes()
        self.count=Counter()
        self.rows=[]
        self.doc_cache={}

    def admit(self,tag,part,source,group,page,begin,q,a):
        self.count[tag+'/verified']+=1
        assert page[begin:begin+len(a)]==a and len(a)>0
        lang='en' if tag=='squad' else 'zh'
        unit=hashed(['EqPage-1',source])
        if len(self.codec.encode(a))>128 or not norm(q) or len(self.codec.encode(q))>180:
            self.count[tag+'/target_or_query']+=1
            return
        fingerprint=key(page).hex()
        if fingerprint not in self.doc_cache:
            if len(page)>120000 or len(page)<300:
                reason='length'
            elif HAZARD.search(page):
                reason='filter'
            else:
                reason=None
            n=0 if reason else len(self.codec.encode(page))
            if not reason and not 1025<=n<=24576:
                reason='length'
            if not reason and part!='assessment' and self.filter.blocked([Turn('image',page)]):
                reason='reserved'
            self.doc_cache[fingerprint]=(reason,n)
        reason,n=self.doc_cache[fingerprint]
        if reason:
            self.count[tag+'/'+reason]+=1
            return
        self.count[tag+'/eligible']+=1
        self.rows.append(dict(id=unit,group=group,tag=tag,lang=lang,source=source,part=part,
            question=q,qhash=key(norm(q)).hex(),text=page,page=fingerprint,n=n,answer=a,
            start=begin,stop=begin+len(a)))

    def english(self):
        titles=set()
        seen=set()
        for part in ('train','dev'):
            corpus=orjson.loads(source_file('en',part).read_bytes())
            for article in corpus['data']:
                title=norm(article['title'])
                if part=='train':
                    titles.add(title)
                elif title in titles:
                    self.count['squad/old_dev_title']+=1
                    continue
                group=key(('squad',title)).hex()
                passages=[clean(s['context']) for s in article['paragraphs']]
                page='\n\n'.join(passages)
                offset=0
                for i,(raw,passage) in enumerate(zip(article['paragraphs'],passages,strict=True)):
                    left=len(raw['context'])-len(raw['context'].lstrip())
                    assert page[offset:offset+len(passage)]==passage
                    for qa in raw['qas']:
                        q=clean(qa['question'])
                        address=('squad',article['title'],i,qa['id'])
                        code=key(address)
                        if part=='train':
                            seen.add(norm(q))
                            record=self.sources.get(code)
                            if record is None or record[0]!='fit':
                                continue
                        elif norm(q) in seen or HAZARD.search(q):
                            self.count['squad/repeated_or_contact']+=1
                            continue
                        for given in qa['answers']:
                            a=clean(given['text'])
                            start=int(given['answer_start'])-left+len(given['text'])-len(given['text'].lstrip())
                            if a and start>=0 and passage[start:start+len(a)]==a:
                                break
                        else:
                            self.count['squad/missing_offset']+=1
                            continue
                        if part=='train':
                            replay(self.codec,record,bytes.fromhex(group),separate(passage,q,a,'en',code[2]))
                        self.admit('squad','fit' if part=='train' else 'assessment',
                                   address,group,page,offset+start,q,a)
                    offset+=len(passage)+2
        print('English',len(self.rows),flush=True)

    def mandarin(self):
        with ZipFile(BAIDU) as archive:
            for tag in ('search','zhidao'):
                with archive.open('raw/trainset/'+tag+'.train.json') as f:
                    for j,line in enumerate(f):
                        if j and not j%20000:
                            print(tag,j,len(self.rows),flush=True)
                        row=orjson.loads(line)
                        fam=key(norm(clean(row.get('question'))))
                        if fam not in self.chinese:
                            continue
                        choice=choose(row)
                        if not choice:
                            continue
                        address,pas,q,a,exact=choice
                        record=self.sources.get(key((tag,address)))
                        if record is None or not exact:
                            continue
                        code=key(address)
                        fn=original if code[0]<142 else separate
                        replay(self.codec,record,fam,fn(pas,q,a,'zh',code[1]))
                        orig=row['documents'][address[1]]['paragraphs']
                        texts=[clean(s) for s in orig]
                        assert texts[address[2]]==pas
                        offset=sum(len(s)+2 for s in texts[:address[2]])+pas.index(a)
                        page='\n\n'.join(texts)
                        self.admit(tag,'assessment' if record[0]=='dev' else 'fit',
                                   (tag,address),fam.hex(),page,offset,q,a)


def separate_sets(records):
    chosen={p:[] for p in PARTS}
    forbidden=set()
    def keys(row):
        return {(k,row[k]) for k in ('group','qhash','page')}
    for lang in ('en','zh'):
        stream=[x for x in records if x['lang']==lang]
        stream.sort(key=lambda x:x['id'])
        assert len({x['id'] for x in stream})==len(stream)
        seen=Counter()
        # Give reserved families precedence even if an article quota is reached.
        for x in stream:
            if x['part']=='assessment':
                forbidden.update(keys(x))
                if lang=='zh' or seen[x['group']]<16:
                    chosen['assessment'].append(x)
                    seen[x['group']]+=1
        for x in stream:
            if (x['part']=='fit' and int(hashed(['selection',x['group']])[:4],16)%16==0
                    and not (keys(x)&forbidden)):
                x['part']='internal'
        for part,limit in (('internal',320),('fit',4096)):
            n=0
            for x in stream:
                if x['part']==part and not (keys(x)&forbidden):
                    chosen[part].append(x)
                    n+=1
                    if n==limit:
                        break
            forbidden.update(k for x in stream if x['part']==part for k in keys(x))
    return chosen


def check(splits):
    old=set()
    detail={}
    for part,items in splits.items():
        cross={(k,r[k]) for r in items for k in ('qhash','page','group')}
        assert not old&cross
        old|=cross
        by={}
        for name in ('en','zh','squad','zhidao','search'):
            bucket=[v for v in items if name in (v['lang'],v['tag'])]
            if not bucket:
                continue
            for r in bucket:
                assert r['answer']==r['text'][r['start']:r['stop']]
                assert r['page']==key(r['text']).hex()
            by[name]=dict(n=len(bucket),groups=len({r['group'] for r in bucket}),
                pages=len({r['page'] for r in bucket}),min_tokens=min(r['n'] for r in bucket),
                median_tokens=float(np.median([r['n'] for r in bucket])),
                max_tokens=max(r['n'] for r in bucket))
        detail[part]=by
    return detail


def corpus(part):
    if part not in PARTS:
        raise ValueError(part)
    ledger=read(REPORT)
    p=LOCAL/(part+'.jsonl.gz')
    if sha(p)!=ledger['packed'][part]:
        raise ValueError('Page selection changed')
    with gzip.open(p) as f:
        yield from map(orjson.loads,f)


def main():
    start=time.monotonic()
    if REPORT.exists():
        raise FileExistsError(REPORT)
    for data in ('spans','passage'):
        for f,h in read(EVIDENCE/'chat'/(data+'.json'))['inputs'].items():
            assert sha(f)==h
    LOCAL.mkdir(parents=True,exist_ok=True)
    roster=Enrol()
    roster.english()
    roster.mandarin()
    split=separate_sets(roster.rows)
    details=check(split)
    files={}
    for name,items in split.items():
        dest=LOCAL/(name+'.jsonl.gz')
        with gzip.GzipFile(str(dest),mode='wb',mtime=0,compresslevel=4) as fp:
            for x in items:
                fp.write(orjson.dumps(x)+b'\n')
        files[name]=sha(dest)
    dependencies=[PLAN,RELEASE,'research/stream_focus_data.py','research/stream_episodes.py',
                  'research/stream_reading.py','research/stream_turns.py',
                  EVIDENCE/'chat/spans.json',EVIDENCE/'chat/passage.json',ASSETS/'bytes.json']
    write(REPORT,dict(inputs={str(k):sha(k) for k in dependencies},
        official_dev=sha(source_file('en','dev')),counts=roster.count,splits=details,
        packed=files,seconds=time.monotonic()-start,invocation=os.getenv('INVOCATION_ID')))
    print(details,flush=True)


if __name__=='__main__':
    main()
