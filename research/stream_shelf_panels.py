"""Open an independent evaluation store and count novel paired questions."""
from __future__ import annotations

from collections import defaultdict, Counter
from pathlib import Path
import gzip
import os
import re
import time

import orjson

from radial.stream_codec import StreamCodec
from research.stream_shelf import (prepare,PUBLIC,SHELF,LIB,read,write,sha,reader,scan,
        ASSETS,EVIDENCE,PLAN,REPORT)
from research.verify_stream_shelf import canon
from research.stream_library import jsonl

PROTOCOL=PUBLIC/'evaluation-sources.md'
NOTE=PUBLIC/'held.json'
CHAT=EVIDENCE/'chat'


def account(part):
    info=read(PUBLIC/f'{part}.json')
    raw=LIB/f'{part}.jsonl.gz'
    assert sha(raw)==info['original']==read(REPORT)['ledger'][raw.name]
    assert all(sha(f)==h for f,h in info['inputs'].items())
    with gzip.open(raw) as fd:
        source=[orjson.loads(line) for line in fd]
    bank={e['id']:e for e in source}
    assert len(bank)==len(source)==info['counts']['total']
    heads={canon(p['head']) for p in source if p['head']}
    families={p['group'] for p in source}
    pages=set()
    fields=Counter()
    complete=Counter()
    paired=Counter()
    counts=Counter()
    independent=Counter()
    length=0
    voc=StreamCodec.load(ASSETS/'bytes.json')
    section_sizes=Counter()
    with reader(part,pictures=False) as db:
        for h,page in scan(SHELF/f'{part}.db'):
            assert h in heads and canon(page.head)==h and page.group in families
            assert not page.pictures and h not in pages and db.lookup(page.head)==page
            pages.add(h)
            view=[page.head]
            by_source=defaultdict(set)
            for i,s in enumerate(page.sections,1):
                p=bank.pop(s['id'])
                assert (p['group'],p['head'],p['loc'],p['source'],canon(p['head']))==(
                      page.group,s['head'],s['location'],s['source'],h)
                view.append(f"[{i}] {s['title']}")
                counts['sections']+=1
                independent[p['source']]+=1
                short=[]
                for k,v in s['facts'].items():
                    counts['facts']+=1
                    fields[p['source']+'/'+k]+=1
                    view.append(k+' '+v)
                    original=p['fields'][k]
                    if k=='original meaning':
                        original=re.sub(r'^\s*/?Meaning\b\s*','',original,flags=re.I)
                    if k in s['abridged']:
                        counts['truncated']+=1
                        assert v.endswith('…') and original.startswith(v[:-1])
                    else:
                        assert v==original
                        if len(voc.encode(v))<=80 and canon(v)!=h:
                            short.append(k)
                            complete[p['source']+'/'+k]+=1
                            by_source[p['source']].add(k)
                section_sizes[len(short)]+=1
            present=sorted({k for v in by_source.values() for k in v})
            if len(present)>1:
                counts['paired']+=1
                for k,g in by_source.items():
                    if g:
                        paired[k]+=1
                    if len(g)>1:
                        paired[k+'/internal']+=1
            text='\n'.join(view)
            assert text==page.text()
            tokens=voc.encode(text)
            assert voc.decode(tokens)==text
            counts.update(tokens=len(tokens),pages=1)
            length=max(length,len(tokens))
    assert length<=560
    assert independent==info['source_sections']
    assert all(counts[k]==info['counts'][k] for k in ('pages','facts','sections','tokens','truncated'))
    return heads,families,dict(heads=len(heads),families=len(families),counts=counts,
        maximum=length,fields=fields,short=complete,paired=paired,section_sizes=section_sizes)


def main():
    if NOTE.exists():
        raise FileExistsError(NOTE)
    start=time.perf_counter()
    parts=('dev','test')
    evidence={}
    seen=set()
    groups=set()
    for part in parts:
        if not (PUBLIC/f'{part}.json').exists():
            prepare(part)
        heads,families,rec=account(part)
        assert not (heads&seen or families&groups)
        seen.update(heads)
        groups.update(families)
        evidence[part]=rec
        print(part,rec['counts'],rec['paired'])
    original=read(PUBLIC/'fit.json')
    path=LIB/'fit.jsonl.gz'
    assert sha(path)==original['original']==read(REPORT)['ledger'][path.name]
    count=0
    for row in jsonl(path):
        assert canon(row['head']) not in seen and row['group'] not in groups
        count+=1
    assert count==original['counts']['total']
    files=[Path(__file__),PROTOCOL,PLAN,PUBLIC/'fit.json',PUBLIC/'check.json',REPORT,
          Path('research/verify_stream_shelf.py'),PUBLIC/'dev.json',PUBLIC/'test.json',
          CHAT/'shelf.json',CHAT/'order.json',CHAT/'packs.json',EVIDENCE/'pretrain/mixture.json',
          EVIDENCE/'preview/camera.json']
    avoid={s for part in parts for s in (read(PUBLIC/f'{part}.json')['index'],str(SHELF/f'{part}.db'))}
    for file in files[-5:]:
        assert not any(s in file.read_text() for s in avoid)
    write(NOTE,dict(bindings={str(f):sha(f) for f in files},training_records=count,
        head_crossings=0,family_crossings=0,parts=evidence,seconds=time.perf_counter()-start,
        run=os.environ.get('INVOCATION_ID')))
    print(sha(NOTE))


if __name__=='__main__':
    main()
