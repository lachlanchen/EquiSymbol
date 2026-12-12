"""Six complete question collections with all options and one fixed order change."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import time

from radial.stream_codec import START,USER,ASSISTANT,END
from research.stream_held import exam
from research.stream_exam_kit import (PUBLIC,PRIVATE,RESERVATION,MINI,MINI_SHA,MINI_REV,
    UPSTREAM,NATIVE_HASH,sha,read,write,audit_sources,native_codec,mini_codec,save_rows,load_rows)


COUNTS={'arc':1172,'arc-easy':2376,'hellaswag':10042,'boolq':3270,'c3-m':1991,'c3-d':1825}
CODES=('native',MINI)
PLAN=PUBLIC/'choices.md'
HEADER=PUBLIC/'options.json'
DRAW=PRIVATE/'options'
GOLD=DRAW/'truth.jsonl.gz'
FIXED=[PLAN,Path('research/stream_choice_roster.py'),Path('research/stream_exam_kit.py')]
ALPH='ABCDEFGH'
CONTEXT=1024
LIMIT=8


def pins():
    return {str(k):sha(k) for k in FIXED}


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


@dataclass(frozen=True)
class Card:
    collection:str
    index:int
    group:str
    text:str
    chat:str
    choices:tuple
    answer:str

    def labels(self):
        ids=[i for i,x in enumerate(self.choices) if x==self.answer]
        if not ids or not 2<=len(self.choices)<=len(ALPH) or not all(self.choices):
            raise ValueError('Malformed question')
        return dict(collection=self.collection,index=self.index,group=digest(self.group),
            n=len(self.choices),keys=ids,lengths=list(map(len,self.choices)),identity=digest(
                (self.collection,self.index,self.group,self.text,self.chat,self.choices)))

    def ask(self,shift):
        opts=self.choices[shift:]+self.choices[:shift]
        c3=self.collection.startswith('c3-')
        cue='只回答正确选项的字母。' if c3 else 'Reply with the letter of the correct option only.'
        return self.chat+'\n'+'\n'.join(f'{letter}. {v}' for letter,v in zip(ALPH,opts))+'\n'+cue


def clean(x):
    return re.sub(r'\[.*?\]','',x.strip().replace(' [title]','. ')).replace('  ',' ')


def bank(key):
    records=exam(key)
    if key.startswith('c3-'):
        j=0
        for lines,questions,group in records:
            context='\n'.join(lines)
            for item in questions:
                query=context+'\n问题：'+item['question']
                yield Card(key,j,group,query+'\n答案：',query,tuple(item['choice']),item['answer'])
                j+=1
        return
    for j,r in enumerate(records):
        if key=='hellaswag':
            choices=tuple(map(clean,r['endings']))
            text=clean(r['activity_label']+': '+r['ctx_a']+' '+r['ctx_b'].capitalize())
            yield Card(key,j,r['source_id'],text,
                'Which ending is most plausible?\n'+text,choices,choices[int(r['label'])])
        elif key=='boolq':
            query=r['passage']+'\nQuestion: '+r['question']+'?'
            yield Card(key,j,r['passage'],query+'\nAnswer:',query,('no','yes'),'yes' if r['answer'] else 'no')
        else:
            choices=tuple(r['choices']['text'])
            answer=choices[r['choices']['label'].index(r['answerKey'])]
            yield Card(key,j,str(j),'Question: '+r['question']+'\nAnswer:',r['question'],choices,answer)


def chat_ids(text,codec,source,limit):
    """Left truncate the user's content only. Keep the ordinary generation frame."""
    if source=='native':
        start=[START,USER]
        end=[END,ASSISTANT]
        body=codec.encode(text)
    else:
        raw=codec.chat(text)
        # Upstream ships a generation template with thinking disabled by default.
        start=codec.chat('')[:4]
        end=codec.chat('')[4:]
        if raw[:len(start)]!=start or raw[-len(end):]!=end:
            raise ValueError('A different chat template must be audited')
        body=raw[len(start):-len(end)]
    room=CONTEXT-limit-len(start)-len(end)
    if room<1:
        raise ValueError('No room for input')
    return start+body[-room:]+end,max(0,len(body)-room)


def request(c,codec,source):
    prefix=codec.encode(c.text)
    comps=[' '+v for v in c.choices]
    options=[codec.encode(v) for v in comps]
    merged=sum(codec.encode(c.text+v)!=prefix+part for v,part in zip(comps,options))
    n=CONTEXT-max(map(len,options))
    if not prefix or n<1 or not all(options):
        raise ValueError('Empty input or overlong completion')
    msg=[chat_ids(c.ask(s),codec,source,LIMIT) for s in (0,1)]
    return dict(collection=c.collection,index=c.index,base=prefix[-n:],parts=options,merged=merged,
           prompts=[k[0] for k in msg],removed=[max(0,len(prefix)-n)]+[x[1] for x in msg])


def describe(cards,system,codec):
    n=0
    merged=0
    items=0
    near=[0]*3
    losses=[0]*3
    counts=[0]*3
    largest=0
    for c in cards:
        row=request(c,codec,system)
        largest=max(largest,max(map(len,row['parts'])))
        n+=1
        merged+=row['merged']
        items+=len(row['parts'])
        for j,dropped in enumerate(row['removed']):
            near[j]+=int(dropped>0)
            losses[j]+=dropped
        counts[0]+=sum(len(row['base'])+len(x)-1 for x in row['parts'])
        for j,p in enumerate(row['prompts'],1):
            counts[j]+=len(p)
        yield row
    return dict(cases=n,choices=items,max_completion=largest,separate_merge_difference=merged,
                truncated=near,lost_prefix=losses,positions=counts)


def arm_file(s,k):
    return DRAW/f'{s}-{k}.jsonl.gz'


def reserve():
    if HEADER.exists() or DRAW.exists():
        raise FileExistsError('Refuse to modify a reservation')
    start=time.monotonic()
    audit_sources()
    source=pins()
    codecs={'native':native_codec(),MINI:mini_codec()}
    DRAW.mkdir(parents=True,exist_ok=False)
    truth=[]
    summary={}
    for key,n in COUNTS.items():
        cards=list(bank(key))
        assert len(cards)==n
        specs=[r.labels() for r in cards]
        assert all(k['index']==j for j,k in enumerate(specs))
        truth.extend(specs)
        info=dict(count=n,groups=len({c.group for c in cards}),
                  keys=Counter(len(r['keys']) for r in specs),options=Counter(len(c.choices) for c in cards),
                  roster=digest([s['identity'] for s in specs]))
        for system,c in codecs.items():
            def examples():
                info[system]=yield from describe(cards,system,c)
            fn=arm_file(system,key)
            h=save_rows(fn,examples())
            info[system]['sha256']=h
            assert info[system]['cases']==n
        print(key,len(cards),[info[k]['truncated'] for k in codecs],round(time.monotonic()-start,1))
        summary[key]=info
    assert pins()==source
    mark=save_rows(GOLD,truth)
    write(HEADER,dict(pins=source,sources=RESERVATION,alphabet=NATIVE_HASH,mini_sha=MINI_SHA,
          mini_source=MINI_REV,mini_files=UPSTREAM,truth=mark,sizes=summary,
          total=len(truth),seconds=time.monotonic()-start,invocation=os.environ.get('INVOCATION_ID'),
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('reserved',sha(HEADER))


def confirm(pin):
    if not pin or sha(HEADER)!=pin:
        raise ValueError('An external source digest is required')
    h=read(HEADER)
    if h['pins']!=pins() or h['sources']!=RESERVATION or h['total']!=sum(COUNTS.values()):
        raise ValueError('Changed sources')
    for key,n in COUNTS.items():
        for k in CODES:
            group=h['sizes'][key][k]
            if group['cases']!=n or group['sha256']!=sha(arm_file(k,key)):
                raise ValueError('Mismatched prompt identities')
    if h['truth']!=sha(GOLD):
        raise ValueError('Unbound correspondence')
    return h


def requests(h,system,key):
    p=arm_file(system,key)
    items=list(load_rows(p,h['sizes'][key][system]['sha256']))
    if len(items)!=COUNTS[key] or any('keys' in r or 'answer' in r or
             (r['collection'],r['index'])!=(key,j) for j,r in enumerate(items)):
        raise ValueError('Unexpected request sequence')
    return items


if __name__=='__main__':
    reserve()
