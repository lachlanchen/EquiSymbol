"""Additional long-document regression using only official DuReader development."""
from collections import Counter
import gzip
import os
import time
from zipfile import ZipFile

import orjson

from research.stream_focus_data import (Enrol,PLAN,LOCAL,PUB,REPORT,PARTS,EVIDENCE,BAIDU,corpus,
                                      key,choose,norm,clean,read,sha,write,check)


SUPPLEMENT=EVIDENCE/'focus-external-plan.md'
EXTERNAL=PUB/'official.json'
DATA=LOCAL/'official.jsonl.gz'


def official():
    record=read(EXTERNAL)
    assert record['packed']==sha(DATA) and record['inputs'][str(REPORT)]==sha(REPORT)
    with gzip.open(DATA) as file:
        yield from map(orjson.loads,file)


def main():
    if EXTERNAL.exists():
        raise FileExistsError(EXTERNAL)
    t=time.monotonic()
    study=Enrol()
    count=Counter()
    assert sha(BAIDU)==read(EVIDENCE/'chat/passage.json')['inputs'][str(BAIDU)]
    banned={key(norm(r['text'])) for part in PARTS for r in corpus(part)}
    with ZipFile(BAIDU) as archive:
        for tag in ('search','zhidao'):
            with archive.open('raw/devset/'+tag+'.dev.json') as f:
                for line in f:
                    count[tag+'/scanned']+=1
                    row=orjson.loads(line)
                    fam=key(norm(clean(row.get('question'))))
                    if fam in study.chinese:
                        count[tag+'/old_family']+=1
                        continue
                    chosen=choose(row)
                    if chosen is None or not chosen[-1]:
                        count[tag+'/inexact']+=1
                        continue
                    address,pas,q,a,_=chosen
                    texts=[clean(s) for s in row['documents'][address[1]]['paragraphs']]
                    assert texts[address[2]]==pas
                    offset=sum(len(s)+2 for s in texts[:address[2]])+pas.index(a)
                    page='\n\n'.join(texts)
                    if key(norm(page)) in banned:
                        count[tag+'/old_document']+=1
                        continue
                    study.admit(tag,'official',('official',tag,address),fam.hex(),page,offset,q,a)
    seen=set()
    records=[]
    for r in sorted(study.rows,key=lambda r:r['id']):
        if r['group'] in seen:
            count['duplicate']+=1
            continue
        seen.add(r['group'])
        records.append(r)
    assert len({r['id'] for r in records})==len(records)
    assert all(bytes.fromhex(r['qhash']) not in study.chinese for r in records)
    summary=check({'official':records})['official']
    with gzip.GzipFile(str(DATA),mode='wb',mtime=0,compresslevel=5) as fp:
        for r in records:
            fp.write(orjson.dumps(r)+b'\n')
    files=[REPORT,SUPPLEMENT,PLAN,'research/stream_focus_data.py','research/stream_focus_external.py']
    write(EXTERNAL,dict(inputs={str(f):sha(f) for f in files},archive=sha(BAIDU),
                        packed=sha(DATA),official=summary,counts=count+study.count,
                        seconds=time.monotonic()-t,run=os.getenv('INVOCATION_ID')))
    print(summary,flush=True)


if __name__=='__main__':
    main()
