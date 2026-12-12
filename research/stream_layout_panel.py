"""Prepare DuReader packets in the publisher's original document order."""
from collections import Counter
import gzip
import os
import time
from zipfile import ZipFile
import orjson

from research.stream_focus_data import (Enrol,LOCAL,PUB,REPORT,PARTS,EVIDENCE,BAIDU,corpus,
                                      key,choose,norm,clean,read,sha,write,check)
from research.stream_focus_external import EXTERNAL,official


PLAN=EVIDENCE/'layout-focus-plan.md'
BASE=PUB/'structure'
FILES=LOCAL/'structure'
SOURCE=BASE/'sources.json'
NEW=FILES/'packets.jsonl.gz'


def packets():
    r=read(SOURCE)
    assert sha(NEW)==r['packets'] and r['inputs'][str(PLAN)]==sha(PLAN)
    with gzip.open(NEW) as f:
        yield from map(orjson.loads,f)


def normalized(x):
    return key(norm(x))


def main():
    if SOURCE.exists():
        raise FileExistsError(SOURCE)
    t=time.monotonic()
    FILES.mkdir(exist_ok=True)
    BASE.mkdir(exist_ok=True)
    planner=Enrol()
    assert sha(BAIDU)==read(EXTERNAL)['archive']
    banned=set(planner.chinese)
    blocked_docs=set()
    blocked_pars=set()
    def avoid(r):
        banned.add(normalized(r['question']))
        blocked_docs.add(normalized(r['text']))
        blocked_pars.update(normalized(p) for p in r['text'].split('\n\n') if len(p.strip())>=16)
    for part in PARTS:
        for r in corpus(part):
            if r['lang']=='zh':
                avoid(r)
    for r in official():
        avoid(r)
    counts=Counter()
    candidates=[]
    with ZipFile(BAIDU) as src:
        for topic in ('search','zhidao'):
            with src.open('raw/devset/'+topic+'.dev.json') as f:
                for line in f:
                    counts[topic+'/all']+=1
                    row=orjson.loads(line)
                    q=clean(row.get('question'))
                    fam=normalized(q)
                    if fam in banned:
                        counts[topic+'/old']+=1
                        continue
                    label=choose(row)
                    if label is None or not label[-1]:
                        counts[topic+'/no_anchor']+=1
                        continue
                    code,prompt,asked,answer,_=label
                    assert asked==q
                    _,i,j,_=code
                    body=[[clean(p) for p in d['paragraphs']] for d in row['documents']]
                    if sum(bool(''.join(doc).strip()) for doc in body)<2:
                        counts[topic+'/single']+=1
                        continue
                    assert prompt==body[i][j] and answer in prompt
                    docs=['\n\n'.join(doc) for doc in body]
                    if blocked_docs.intersection(map(normalized,docs)) or normalized(prompt) in blocked_pars:
                        counts[topic+'/earlier_document']+=1
                        continue
                    start=(sum(len(d)+3 for d in docs[:i])+sum(len(p)+2 for p in body[i][:j])+
                           prompt.index(answer))
                    whole='\n\n\n'.join(docs)
                    planner.admit(topic,'packets',('packets',topic,code),fam.hex(),whole,start,q,answer)
    seen=set()
    for r in sorted(planner.rows,key=lambda x:x['id']):
        if r['group'] in seen:
            counts['repeated_question']+=1
            continue
        seen.add(r['group'])
        candidates.append(r)
    assert all(bytes.fromhex(r['qhash']) not in banned for r in candidates)
    stats=check({'packets':candidates})['packets']
    with gzip.GzipFile(str(NEW),mode='wb',mtime=0,compresslevel=4) as f:
        for r in candidates:
            f.write(orjson.dumps(r)+b'\n')
    deps=(PLAN,REPORT,EXTERNAL,PUB/'verification.json','research/stream_focus_data.py',
        'research/stream_focus_external.py','research/stream_layout_panel.py','research/stream_reading.py')
    write(SOURCE,dict(inputs={str(p):sha(p) for p in deps},source=sha(BAIDU),
          packets=sha(NEW),groups=stats,screening=counts+planner.count,seconds=time.monotonic()-t,
          run=os.getenv('INVOCATION_ID')))
    print(stats,sha(SOURCE),flush=True)


if __name__=='__main__':
    main()
