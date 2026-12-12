"""Reserve whole articles, both exchanges, arithmetic families and translations."""
from __future__ import annotations

import os
import resource
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

from research.stream_exam_kit import (PUBLIC,PRIVATE,RESERVATION,MINI,MINI_SHA,MINI_REV,
    UPSTREAM,NATIVE_HASH,sha,read,write,audit_sources,native_codec,mini_codec,save_rows,load_rows)
from research.stream_held import OLD,RAW,exam,norm
from research.stream_choice_roster import CODES,digest,chat_ids
from research.stream_numbers_panel import verify as numbers,PANEL


FOLDER=PRIVATE/'open'
PLAN=PUBLIC/'open.md'
ROSTER=PUBLIC/'replies.json'
SOURCES=[PLAN,PANEL,Path('evidence/stream-v1/basic-numbers-plan.md'),
        *(Path('research')/(name+'.py') for name in (
          'stream_numbers_panel','stream_reply_roster','stream_choice_roster','stream_exam_kit'))]
CAPS=dict(numbers=24,mgsm=24,xquad=48,mlqa=48,grounded=48,paired=48,translate=192)
GROUPS=tuple(CAPS)
GOLD=FOLDER/'references.jsonl.gz'
RAW_STIMULI=FOLDER/'material.jsonl.gz'


def pins():
    return {str(p):sha(p) for p in SOURCES}


def stimuli(group,system):
    return FOLDER/(system+'-'+group+'.jsonl.gz')


def reading(p,q,lang):
    return p+'\n'+q+'\n'+('Answer briefly using the passage.' if lang=='en' else '请根据原文简短回答。')


def translation(s,target):
    return ('Translate into English.' if target=='en' else '请翻译成中文。')+'\n'+s


def xquad(lang):
    return read(RAW/('xquad.'+lang+'.json'))['data']


def forms(question,passage,substring=False):
    raw=[a['text'] for a in question['answers']]
    return tuple(dict.fromkeys(a for a in raw if a.strip() and (not substring or a in passage)))


def screening():
    titles=set()
    texts=set()
    asks=set()
    for f in OLD[:2]:
        for c in read(f):
            titles.add(norm(c['article']))
            texts.add(norm(c['passage']))
            asks.update(norm(a['question']) for a in c['questions'])
    for lang in ('en','zh'):
        for row in xquad(lang):
            titles.add(norm(row['title']))
            for entry in row['paragraphs']:
                texts.add(norm(entry['context']))
                asks.update(norm(q['question']) for q in entry['qas'])
    return titles,texts,asks


def unique(left,right):
    return bool(left and right and all(norm(x) and norm(y) and norm(x) not in norm(y)
        and norm(y) not in norm(x) for x in left for y in right))


def pair(para,lang,codec,excluded):
    text=para['context']
    bad_text,bad_q=excluded
    if not norm(text) or norm(text) in bad_text or len(para['qas'])<2:
        return
    valid=[]
    for q in para['qas']:
        query=q['question']
        if not norm(query) or norm(query) in bad_q or len(codec.encode(reading(text,query,lang)))>960:
            continue
        ref=forms(q,text,True)
        if ref:
            valid.append(dict(id=q['id'],question=query,answers=ref))
    for x,y in combinations(valid,2):
        if (x['id']!=y['id'] and norm(x['question'])!=norm(y['question'])
            and unique(x['answers'],y['answers'])):
            return text,(x,y)


def fresh(lang,codec):
    blocked,texts,asks=screening()
    grouped={}
    for doc in exam('mlqa-'+lang):
        title=norm(doc['title'])
        if not title or title in blocked or title in grouped:
            continue
        for p in doc['paragraphs']:
            candidate=pair(p,lang,codec,(texts,asks))
            if candidate is not None:
                grouped[title]=candidate
                break
    ranked=sorted(grouped,key=lambda title:digest(('answer-1',lang,title)))
    records=[]
    for title in ranked:
        passage,questions=grouped[title]
        if norm(passage) in texts or any(norm(q['question']) in asks for q in questions):
            continue
        texts.add(norm(passage))
        asks.update(norm(q['question']) for q in questions)
        records.append(dict(lang=lang,article=title,passage=passage,key=digest((lang,title)),
                     questions=questions,words=len(codec.encode(passage))))
        if len(records)==256:
            break
    if len(records)<2:
        raise ValueError('Not enough usable articles')
    for r in records:
        r['donor']=min((u for u in records if u is not r),
                      key=lambda u:abs(u['words']-r['words']))['key']
    return records,dict(candidates=len(grouped),selected=len(records),
            keys=digest([u['key'] for u in records]),unique_questions=len({
                norm(q['question']) for u in records for q in u['questions']}))


def entry(g,lang,family,prompt,answers,*,condition='intact',**other):
    if not prompt or not answers or not all(isinstance(a,str) and a.strip() for a in answers):
        raise ValueError('Missing source or reference')
    return dict(task=g,language=lang,unit=family,mode=condition,text=prompt,
                answers=list(answers),**other)


def paired_pages(groups,g):
    bank={item['key']:item for item in groups}
    assert len(groups)==len(bank)
    for i,row in enumerate(groups):
        lang=row['lang']
        donor=bank[row['donor']]
        assert donor['lang']==lang and row['passage']!=donor['passage']
        for j,q in enumerate(row['questions']):
            for kind,src in [('intact',row),('exchanged',donor)]:
                prompt=reading(src['passage'],q['question'],lang)
                yield entry(g,lang,row['key'],prompt,q['answers'],condition=kind,
                         index=i,slot=j,article=row['article'],source=src['passage'],question=q['question'],
                         article_id=q['id'],evidence=src['key'],origin=row.get('corpus',g))


def examples(codec,stats):
    for r in numbers():
        yield entry('numbers',r['language'],r['family'],r['request'],[r['answer']],
                  op=r['operation'],band=r['length'])
    mg=[]
    for lang in ('en','zh'):
        labels=[]
        for j,line in enumerate((RAW/f'mgsm_{lang}.tsv').read_text().splitlines()):
            text,a=line.split('\t')
            suffix='Give the final number only.' if lang=='en' else '只给出最后的数字。'
            yield entry('mgsm',lang,str(j),text+'\n'+suffix,[a],index=j)
            labels.append(a.replace(',',''))
        mg.append(labels)
        for idx,article in enumerate(xquad(lang)):
            title=norm(article['title'])
            for p in article['paragraphs']:
                for q in p['qas']:
                    yield entry('xquad',lang,digest((lang,title)),
                          reading(p['context'],q['question'],lang),forms(q,p['context']),
                          source=p['context'],question=q['question'],article_id=q['id'],index=idx)
    assert len(mg[0])==250 and mg[1]==mg[0]
    ids=[]
    for lang in ('en','zh'):
        rows,details=fresh(lang,codec)
        stats[lang]=details
        ids.append({q['id'] for item in rows for q in item['questions']})
        yield from paired_pages(rows,'mlqa')
    stats['shared_ids']=len(ids[0]&ids[1])
    for f,g in zip(OLD[:2],('grounded','paired')):
        yield from paired_pages(read(f),g)
    parallel=read(OLD[-1])
    for idx,r in enumerate(parallel):
        for language,source in [('en','zh'),('zh','en')]:
            yield entry('translate',language,r['key'],translation(r[source],language),
                  [r[language]],origin=r['corpus'],index=idx,source=r[source])


def prepare():
    if ROSTER.exists() or FOLDER.exists():
        raise FileExistsError('Keep previous reply reservation')
    t=time.monotonic()
    audit_sources()
    tag=pins()
    codecs={'native':native_codec(),MINI:mini_codec()}
    stats={}
    items=list(examples(codecs['native'],stats))
    counts=Counter(u['task'] for u in items)
    assert counts==dict(numbers=1280,mgsm=500,xquad=2380,grounded=256,paired=256,translate=256,
                        mlqa=4*(stats['en']['selected']+stats['zh']['selected']))
    for idx,v in enumerate(items):
        v['id']=digest([idx,v['task'],v['language'],v['unit'],v['text']])
    FOLDER.mkdir(parents=True,exist_ok=False)
    manifest={}
    for g in GROUPS:
        subset=[t for t in items if t['task']==g]
        info=dict(count=len(subset),units=len({t['unit'] for t in subset}),
             by_language=Counter(t['language'] for t in subset),ids=digest([v['id'] for v in subset]))
        for arm,c in codecs.items():
            out=[]
            for v in subset:
                seq,lost=chat_ids(v['text'],c,arm,CAPS[g])
                out.append(dict(id=v['id'],prompt=seq,lost=lost))
            info[arm]=dict(sha256=save_rows(stimuli(g,arm),out),truncated=sum(x['lost']>0 for x in out),
                           positions=sum(len(x['prompt']) for x in out))
        if g=='numbers':
            c=codecs['native']
            out=[dict(id=v['id'],prompt=c.encode(v['text']+('\nAnswer:' if v['language']=='en'
                                      else '\n答案：')),lost=0) for v in subset]
            info['corpus']=dict(sha256=save_rows(stimuli(g,'corpus'),out),
                  truncated=0,positions=sum(len(x['prompt']) for x in out))
        print(g,len(subset),[info[k]['truncated'] for k in codecs],round(time.monotonic()-t,1))
        manifest[g]=info
    questions=save_rows(RAW_STIMULI,({k:v for k,v in x.items() if k!='answers'} for x in items))
    truth=save_rows(GOLD,({k:v for k,v in x.items() if k in
                   ('id','answers','language','task','unit')} for x in items))
    assert tag==pins()
    write(ROSTER,dict(sets=manifest,mlqa=stats,pins=tag,sources=RESERVATION,
                 mini_sha=MINI_SHA,revision=MINI_REV,mini_files=UPSTREAM,
                 alphabet=NATIVE_HASH,truth=truth,questions=questions,total=len(items),
                 seconds=time.monotonic()-t,invocation=os.environ.get('INVOCATION_ID'),
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('reserved',sha(ROSTER),stats)


def confirm(external):
    if not external or sha(ROSTER)!=external:
        raise ValueError('Need external roster hash')
    r=read(ROSTER)
    if (r['pins']!=pins() or r['sources']!=RESERVATION or sha(GOLD)!=r['truth'] or
          sha(RAW_STIMULI)!=r['questions'] or set(r['sets'])!=set(GROUPS)):
        raise ValueError('Unexpected roster')
    for g,h in r['sets'].items():
        for model in (*CODES,'corpus') if g=='numbers' else CODES:
            if sha(stimuli(g,model))!=h[model]['sha256']:
                raise ValueError('Changed request file')
    return r


def inputs(header,g,k):
    r=header['sets'][g]
    rows=list(load_rows(stimuli(g,k),r[k]['sha256']))
    if len(rows)!=r['count'] or digest([v['id'] for v in rows])!=r['ids']:
        raise ValueError('Changed order')
    if any(set(row)!={'id','prompt','lost'} for row in rows):
        raise ValueError('Not an answer-blind list')
    return rows


if __name__=='__main__':
    prepare()
