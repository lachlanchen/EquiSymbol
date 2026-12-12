"""Reserve paired questions without any model predictions or generation code."""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import os
import re
import time

from radial.stream_codec import StreamCodec
from radial.stream_shelf import normalized
from research.stream_shelf import (scan,PUBLIC,SHELF,ASSETS,sha,read,write,reader,LABELS)
from research.stream_instructions import HAZARD,LOOP
from research.stream_questions import HAN

LOCAL=SHELF/'questions.json'
PUBLIC_DATA=PUBLIC/'questions.json'
AGREED=PUBLIC/'questions.md'
PARTS=('test','fit')
CHOICES=('hanziyuan','shuowen','unihan','books','roots','affixes','origin','parts')
CENSUS='5896e5d9c9d5e8b46c7b2469dd4f5425269a5357f6352104db0bf6bf7fdc4d36'
CAP=8


def digest(s):
    if not isinstance(s,str):
        s=json.dumps(s,separators=(',',':'),ensure_ascii=False)
    return hashlib.sha256(s.encode()).hexdigest()


def labels(source,*fields):
    return tuple((source,f) for f in fields)


def form(*fields):
    return labels('english-formation',*fields)


COMPOSITE=form('parts','base','source form','source language','formation')
FROM=labels('english-history','origin')
KEYS={
 'hanziyuan':(labels('hanziyuan','original meaning'),
             labels('hanziyuan','analysis','pictured forms','older forms','notes')),
 'shuowen':(labels('shuowen','說文'),labels('shuowen','反切','聲符','部首','部件')),
 'unihan':(labels('unihan','Mandarin'),labels('unihan','definition','Cantonese','strokes','radical')),
 'books':(tuple((b,'entry') for b in ('ayto','jin-root','jin-affix')),FROM+COMPOSITE),
 'roots':(labels('root-family','examples'),labels('root-family','language')),
 'affixes':(labels('english-affix','meaning'),labels('english-affix','type')),
 'origin':(FROM,form('source form','parts','base','source language','formation')),
 'parts':(form('parts'),form('base','prefix','suffix','formation','root form')),
}
assert tuple(KEYS)==CHOICES


def patterns(word):
    if HAN.fullmatch(word):
        return CHOICES[:3]
    else:
        candidates=['roots','affixes'] if word.isprintable() and 1<=len(word)<=32 else []
        if re.fullmatch('[A-Za-z]{2,25}',word):
            candidates.extend(('books','origin','parts'))
        return candidates


def pair(page,group,voc):
    a,b=KEYS[group]
    all_fields=set(a+b)
    items={}
    for s in page.sections:
        for k,v in s['facts'].items():
            f=(s['source'],k)
            if f not in all_fields or k in s['abridged'] or f in items:
                continue
            if not normalized(v) or normalized(v)==normalized(page.head):
                continue
            n=len(voc.encode(v))
            if n>80:
                continue
            items[f]=dict(source=f[0],field=f[1],reference=v,length=n,section=s['id'])
    for x in a:
        if x not in items:
            continue
        for y in b:
            if y not in items:
                continue
            m,n=[normalized(items[f]['reference']) for f in (x,y)]
            if not (m in n or n in m):
                return (items[x],items[y])
    return None


def candidates(part,codec):
    counts=Counter()
    chosen=defaultdict(list)
    for key,page in scan(SHELF/(part+'.db')):
        assert normalized(page.head)==key
        sources={s['source'] for s in page.sections}
        checked=None
        for group in patterns(page.head):
            if all(s not in sources for s,k in KEYS[group][0]):
                continue
            if checked is None:
                text=page.text()
                checked=not (HAZARD.search(text) or LOOP.search(text) or '\x00' in text or '\ufffd' in text)
            if not checked:
                break
            fields=pair(page,group,codec)
            if fields is None:
                continue
            rank=digest(['entry-pair-1',part,group,key])
            names=tuple(f['field'] for f in fields)
            item=rank,key,page.group,names
            chosen[group].append(item)
            counts[group]+=1
    members=set()
    roster=[]
    for group in CHOICES:
        local=[]
        for rank,key,family,names in sorted(chosen[group]):
            if family in members:
                continue
            members.add(family)
            local.append((group,rank,key,family,names))
            if len(local)==CAP:
                break
        roster.extend(local)
    return counts,roster


def donors(roster):
    if len(roster)<2:
        raise ValueError('Need an independent donor')
    for i,(group,rank,key,family,names) in enumerate(roster):
        others=[(i+d)%len(roster) for d in range(1,len(roster))]
        options=[j for j in others if roster[j][0]==group]
        matched=[j for j in options if roster[j][4]==names]
        yield (matched or options or others)[0]


def ask(head,source,field,zh):
    name=LABELS[source]
    if zh:
        return f'查阅词典中“{head}”的条目，把 {name} 里“{field}”一栏的值原样抄给我，省略标题和其他内容。'
    return f'For “{head}”, look up the {name} record. Copy the value under “{field}” exactly, without the label or any other text.'


def record(part,codec):
    info=read(PUBLIC/(part+'.json'))
    assert sha(SHELF/(part+'.db'))==info['index']
    counts,roster=candidates(part,codec)
    held=[]
    publish=[]
    with reader(part) as db:
        for i,((group,rank,key,family,names),j) in enumerate(zip(roster,donors(roster),strict=True)):
            doc=db.lookup(key)
            assert normalized(doc.head)==key and doc.group==family
            assert rank==digest(['entry-pair-1',part,group,key])
            two=pair(doc,group,codec)
            assert tuple(f['field'] for f in two)==names
            evidence=[]
            for n,rec in enumerate(two):
                zh=(i+n)%2
                query=ask(doc.head,rec['source'],rec['field'],zh)
                rec.update(language='zh' if zh else 'en',question=query)
                evidence.append(dict(field=rec['field'],source=rec['source'],language=rec['language'],
                       section=rec['section'],reference_sha=digest(rec['reference']),tokens=rec['length'],
                       question_sha=digest(query),in_question=normalized(rec['reference']) in normalized(query)))
                assert len(codec.encode(query))+560+len(codec.encode(doc.head))+112+20<=1024
            obj=dict(ordinal=i,group=group,family=family,rank=rank,head_sha=digest(doc.head),
                     page_sha=digest(doc.text()),donor=j,same_fields=roster[j][4]==names,
                     questions=evidence)
            publish.append(obj)
            held.append(dict(obj,head=doc.head,questions=two))
    assert len(set(x['family'] for x in publish))==len(held)
    total=Counter(r['group'] for r in held)
    print(part,'eligible',counts,'admitted',total,'matched',sum(r['same_fields'] for r in held))
    return held,dict(eligible=counts,selected=total,cases=publish)


def checks():
    files=[Path(__file__),AGREED, PUBLIC/'evaluation-sources.md',
           *(PUBLIC/(k+'.json') for k in ('fit','test','held','check')),
           Path('research/stream_questions.py'),Path('research/stream_shelf.py'),
           Path('research/stream_instructions.py'),Path('radial/stream_shelf.py'),
           ASSETS/'bytes.json']
    return {str(x):sha(x) for x in files}


def enrolled(expected):
    if not expected or sha(PUBLIC_DATA)!=expected:
        raise ValueError('Supply the sealed question roster')
    public=read(PUBLIC_DATA)
    if checks()!=public['pins'] or sha(LOCAL)!=public['private']:
        raise ValueError('Changed enrolled questions')
    return read(LOCAL)


def main():
    t=time.monotonic()
    if PUBLIC_DATA.exists() or LOCAL.exists():
        raise FileExistsError(PUBLIC_DATA)
    pins=checks()
    assert sha(PUBLIC/'held.json')==CENSUS
    codec=StreamCodec.load(ASSETS/'bytes.json')
    questions={}
    output={}
    for part in PARTS:
        questions[part],output[part]=record(part,codec)
    assert not ({r['family'] for r in questions['test']}&{r['family'] for r in questions['fit']})
    assert checks()==pins
    write(LOCAL,questions)
    write(PUBLIC_DATA,dict(pins=pins,private=sha(LOCAL),splits=output,
          seconds=time.monotonic()-t,invocation=os.environ.get('INVOCATION_ID')))
    print(sha(PUBLIC_DATA))


if __name__=='__main__':
    main()
