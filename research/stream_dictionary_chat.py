"""Derive assistant supervision from authenticated training evidence.

This module is used only while preparing data. Neither request interpretation nor
answer construction in the deployed model depends on the training prompts.
"""
from pathlib import Path
import random

from research.stream_turns import Corpus,Turn,key
from research.stream_shelf import SHELF,PLAN,PUBLIC,scan,sha,read
from research.stream_instructions import HAZARD,LOOP
from research.stream_questions import (available,prompt,response,history,english_history,
       subject,LONG,HISTORY,FAMILY,REQUEST,CITES,SHORT,EMPTY,UNAVAILABLE,DIRECT,HAN)


def entry(head,question,text,answer,picture=False):
    turns=[Turn('image',head)] if picture else []
    return turns+[Turn('user',question),Turn('lookup',head,'entry'),
                 Turn('source',text),Turn('assistant',answer)]


def episodes(name,page,empty=False):
    """Deterministic local draws. No sequence or candidate text from a held split."""
    head=page.head
    facts=available(page)
    if not facts:
        return
    rng=random.Random(int.from_bytes(key(('page-v1',name)),'little'))
    han=bool(HAN.search(head))
    one=han and len(head)==1
    text=page.text()

    def single(f,group,zh=None,picture=None,force_short=False):
        zh=(int(rng.random()<(.56 if han else .16)) if zh is None else int(zh))
        picture=rng.random()<(.25 if one else .10) if picture is None else picture
        fact=facts[f]
        q=prompt(fact,head,zh,rng,picture=picture)
        cite=(rng.random()<.20 and not force_short) or fact.abridged
        brief=force_short or rng.random()<.43
        modifier=rng.choice(SHORT[zh]) if brief and f not in LONG else ''
        if cite and not force_short:
            modifier=rng.choice(CITES[zh])
        m=rng.randrange(100)
        part=REQUEST[zh]
        answer=response(fact,head,zh,rng,cite=cite,brief=brief)
        if m<11:
            # Source-as-input, entirely before the answer.
            if m%2:
                return group,[Turn('image',text),Turn('user',q+modifier),Turn('assistant',answer)]
            return group,[Turn('user',q+modifier),Turn('source',text),Turn('assistant',answer)]
        if m<15 and not cite and not fact.abridged and f not in ('entry','paragraph'):
            turns=[Turn('image',head)] if picture else []
            return group,turns+[Turn('user',rng.choice(DIRECT[zh])+q+modifier),Turn('assistant',answer)]
        return group,entry(head,rng.choice(part)+q+modifier,text,answer,picture)

    # Titles receive a stable mix of field readings and requests, including
    # distinct questions for the same page and comparisons across sections.
    if one:
        fields=list(facts)
        rng.shuffle(fields)
        chosen=[]
        for wanted in ('Mandarin','definition','radical','strokes','meaning'):
            if wanted in fields and rng.random()<.68:
                chosen.append(wanted)
        for f in fields:
            if f not in chosen:
                chosen.append(f)
            if len(chosen)>=6:
                break
        for f in chosen:
            yield single(f,'han-reading',force_short=rng.random()<.30)
        if any(f in facts for f in ('glyph origin','analysis','說文')):
            for zh in (0,1):
                picture=rng.random()<.38
                stems=tuple(s for s in HISTORY[zh] if not picture or not any(t in s for t in ('character @','glyph @','汉字@','@这个字')))
                query=rng.choice(stems).replace('@',subject(head,zh,rng,picture))
                reply=history(page,facts,zh)
                if reply:
                    yield 'han-history',entry(head,query,text,reply,picture)
    else:
        if 'origin' in facts:
            yield single('origin','origin')
            if rng.random()<.14 and any(f in facts for f in ('parts','source form','root form')):
                zh=int(rng.random()<.22)
                picture=rng.random()<.1
                question=rng.choice(FAMILY[zh]).replace('@',subject(head,zh,rng,picture))
                yield 'origin-long',entry(head,question,text,english_history(page,facts,zh),picture)
        if 'meaning' in facts:
            yield single('meaning','word-meaning' if han else 'affix')
        if 'entry' in facts or 'paragraph' in facts:
            yield single('entry' if 'entry' in facts else 'paragraph','books',zh=0 if
                         facts.get('entry') and facts['entry'].source=='ayto' else 1)
        fields=[f for f in facts if f not in {'origin','meaning','entry','paragraph'}]
        if fields:
            rng.shuffle(fields)
            backup=next((f for f in ('parts','source language','type','examples') if f in fields),None)
            if backup and rng.random()<.34:
                fields.remove(backup)
                fields.insert(0,backup)
            chosen=fields[:min(len(fields),2 if rng.random()<.16 or 'type' in facts else 1)]
            for f in chosen:
                yield single(f,'morphology')
    if len(facts)>1 and (one or rng.random()<.084):
        a,b=rng.sample(list(facts.values()),2)
        zh=int(rng.random()<(.62 if han else .25))
        picture=rng.random()<.25
        q1=prompt(a,head,zh,rng,picture=picture)
        q2=prompt(b,head,zh,rng,follow=True)
        turns=entry(head,q1,text,a.text,picture)
        turns.extend((Turn('user',q2),Turn('assistant',b.text)))
        yield 'reading-follow',turns

    if empty:
        # Genuine observed head, with the reference collection experimentally
        # unavailable. The model sees the same null-source token as during service.
        zh=int(rng.random()<(.60 if han else .25))
        picture=rng.random()<.20
        q=prompt(rng.choice(list(facts.values())),head,zh,rng,picture=picture)
        result=rng.choice(EMPTY[zh]).replace('@',head)
        yield 'absent-entry',entry(head,q,'∅',result,picture)
    if rng.random()<(.12 if one else .014):
        # These are requests for *named* fields, so omissions are observable
        # without making a historical claim about what evidence exists elsewhere.
        inventory=('Cantonese','反切','聲符','old chinese zhengzhang','phonetic family') if han else (
                       'root form','examples','source language','ancestor','type')
        missing=[s for s in inventory if s not in facts]
        if missing:
            name0=rng.choice(missing)
            zh=int(rng.random()<(.60 if han else .20))
            q=(f'请给出{head}词条中的“{name0}”字段。' if zh else
               f'Look up the “{name0}” field of the entry for {head}.')
            yield 'absent-field',entry(head,q,text,rng.choice(UNAVAILABLE[zh]).replace('@',head))


def run():
    fit=PUBLIC/'fit.json'
    verified=PUBLIC/'check.json'
    data=read(fit)
    audit=read(verified)
    assert audit['fit']==sha(fit) and data['partition']=='fit'
    assert all(sha(f)==digest for f,digest in data['inputs'].items())
    db=SHELF/'fit.db'
    assert sha(db)==data['index']
    ds=Corpus('shelf',[fit,verified,PLAN,Path(__file__),'research/stream_questions.py',
                 'radial/stream_shelf.py','research/stream_instructions.py','research/stream_shelf.py'])
    for n,(name,page) in enumerate(scan(db)):
        t=page.text()
        ds.counts['titles']+=1
        if HAZARD.search(t) or LOOP.search(t) or '\x00' in t or '\ufffd' in t:
            ds.counts['contact, repetition or artifact']+=1
            continue
        # Hold together requests for each normalized entry including its
        # historical family and visible-source variants.
        family=('shelf',page.group)
        k=0
        for group,turns in episodes(name,page,empty=key(name)[0]<12):
            source=('entry-v1',name,tuple(s['id'] for s in page.sections),k)
            k+=1
            ds.counts['attempts']+=1
            if ds.group(group).add(source,family,turns):
                ds.counts['accepted']+=1
                ds.counts['picture handle']+=int(turns[0].role=='image' and turns[0].text==page.head)
        if not k:
            ds.counts['no usable field']+=1
        if (n+1)%25000==0:
            print('shelf',n+1,ds.counts['accepted'],flush=True)
    assert ds.counts['titles']==data['counts']['pages']
    assert sha(db)==data['index']
    ds.close()


if __name__=='__main__':
    run()
