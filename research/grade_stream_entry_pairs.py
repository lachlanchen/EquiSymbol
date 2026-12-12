"""Privately reconstruct book addresses, prompts, stops, glyphs and field credits.

This process uses the tokenizers and pictures but never executes a decoder.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import re
import resource
import time
import unicodedata
import torch

import numpy as np
from types import SimpleNamespace

from radial.stream_codec import END,LIMIT,READ
from radial.stream_actions import Alphabet,Spellings
from radial.stream_factor_code import VisualChannel
from radial.stream_partner import ENTRIES,CONTENT,STOPS,request
from radial.stream_consult import attach,head,INDEX,GUIDE,INSERT,visual
from radial.stream_dialogue import split_request
from radial.stream_shelf import normalized
from research.emit_stream_entry_pairs import (DEPLOY,HERE,BUDGET,ROSTER,ROUTES,CONDITIONS,
        contract,freeze,rows,paths,measured,digest,PARTS,reader,enrolled,sha,read,write,
        Bank,output,OpenModel,native_prefix,page_digest)
from research.stream_exam_kit import load_rows
from research.stream_questions import EMPTY
from research.grade_stream_replies import intervals
from research.stream_entry_pairs import CHOICES


RESULT=HERE/'result.json'
SEED=3560123
LOOSE=("couldn't find","could not find","cannot find","can't find","no entry","not listed",
       "not found","not available","not provided","no record","no information","don't know",
       "do not know","cannot verify","unable to","not sure","can't verify","not included",
       "doesn't give","don't have","insufficient","unknown",
       "没查到","未查到","没找到","未找到","找不到","未收录","没有收录","没有找到","查不到",
       "未列出","没有列出","未提供","没有提供","无法","不能确定","不确定","不清楚","不知道",
       "不详","未给出","没有给出","暂无","无此","未见","缺少")
ALL=('native','native_exchanged','native_missing','disabled','combined',
     'combined_exchanged','combined_missing','stock')


def same_json(a,b):
    return json.dumps(a,ensure_ascii=False,sort_keys=True)==json.dumps(b,ensure_ascii=False,sort_keys=True)


def validate(route,pin):
    file=freeze(route)
    if not pin or sha(file)!=pin:
        raise ValueError('Each arm requires its external digest')
    h=read(file)
    spec=h['spec']
    if spec!=contract(route,spec['package'],spec.get('numerical')):
        raise ValueError('Implementation changed')
    if set(h['records'])!=set(PARTS):
        raise ValueError('Missing cohort')
    items=enrolled(ROSTER)
    for part in PARTS:
        checks=[]
        roster=list(rows(items[part]))
        logs=h['records'][part]
        if set(logs['records'])!={str(i) for i in range(len(items[part]))}:
            raise ValueError('Missing case')
        for i in range(len(items[part])):
            out,record=paths(route,part,i)
            if sha(record)!=logs['records'][str(i)]:
                raise ValueError('Mismatched ledger')
            r=read(record)
            if (r['part']!=part or r['index']!=i or r['requests']!=digest(roster[2*i:2*i+2])
                   or r['spec']!=spec or r['sha256']!=sha(out)):
                raise ValueError('Earlier trial changed')
            pair=list(load_rows(out,r['sha256']))
            if measured(pair)!=r['counts'] or len(pair)!=2:
                raise ValueError('Mismatched invocation counts')
            checks.append(r['counts'])
        if any(sum(v[k] for v in checks)!=t for k,t in logs['counts'].items()):
            raise ValueError('Aggregate costs differ')
    return h


def emitted(mode,part,items):
    header=read(freeze(mode))['records'][part]
    for i in range(len(items)):
        out,file=paths(mode,part,i)
        if sha(file)!=header['records'][str(i)]:
            raise ValueError('Wrong output digest')
        yield from load_rows(out,read(file)['sha256'])


def native_trace(ev,prompt_length):
    if len(ev['steps'])!=len(ev['tokens']) or ev['width']!=prompt_length:
        raise ValueError('Wrong trace length')
    for k,step in zip(ev['tokens'],ev['steps']):
        if step['token']!=k or not math.isfinite(step['logp']):
            raise ValueError('Mismatched native step')


def native_response(channel,r,bank,x,y,invalid_codec=None):
    if (x,y)!=(r['prompt'],r['copy']):
        raise ValueError('Changed text or evidence')
    ev=r['raw']
    native_trace(ev,len(x))
    ids=ev['tokens']
    if not 1<=len(ids)<=BUDGET:
        raise ValueError('Unexpected generation length')
    if invalid_codec is not None and ids[0]==READ:
        try:
            split_request(invalid_codec,ids)
        except (ValueError,UnicodeError):
            pass
        else:
            raise ValueError('Expected a malformed request')
        event='invalid_request'
    else:
        event='eos' if ids[-1]==END else 'cap'
        if any(i>=LIMIT for i in (ids[:-1] if event=='eos' else ids)):
            raise ValueError('Control in reply')
        if event=='cap' and len(ids)!=BUDGET:
            raise ValueError('Missing stop')
    s=output(channel,ids,event,bank=bank)
    if not same_json(s.receipt(),r['output']) or s.stop!=ev['stop']:
        raise ValueError('Different native image or stop')
    return s


def partner_response(channel,dest,log,parts,system,bank,basis,limit):
    r=request(channel,parts,system=system)
    if not same_json(r.describe(),log['request']) or log['basis']!=basis:
        raise ValueError('Different multimodal input or output basis')
    ids=log['output']['actions']
    if not 1<=len(ids)<=limit or any(i>=CONTENT for i in ids[:-1]):
        raise ValueError('Invalid partner generation')
    event='eos' if ids[-1] in STOPS else 'control' if ids[-1]>=CONTENT else 'cap'
    if event=='cap' and len(ids)!=limit:
        raise ValueError('Early stop')
    for k,c in zip(ids,log['scores'],strict=True):
        if k!=c['action'] or k!=c['raw'] or not math.isfinite(c['log_p']):
            raise ValueError('Non-greedy or nonfinite partner response')
    s=output(channel,ids,event,bank=bank,destination=dest,entries=ENTRIES)
    if not same_json(s.receipt(),log['output']):
        raise ValueError('Altered output shape')
    return s


def inspect_one(mode,qwen,basis,agent,row,record):
    native=mode=='native'
    codec=agent.model.codec
    shelf=agent.model.shelf
    call=record['call']
    question=row['question']
    if (row['id']!=record['id'] or digest(question)!=record['question_sha'] or
                set(record['replies'])!=set(CONDITIONS[mode])):
        raise ValueError('Wrong question')
    q=agent.see(question)
    ch=agent.channel
    base=visual(agent.model,q)
    key=None
    original=None
    def external(log,parts,system='',bank=None,limit=BUDGET):
        return partner_response(qwen,ch,log,parts,system,bank,basis,limit)
    if call is not None:
        if native:
            form=call['raw']['tokens']
            native_trace(call['raw'],len(native_prefix(codec,question)[0]))
            key,field=split_request(codec,form)
            if call['raw']['stop']!='eos' or not len(form)<=BUDGET:
                raise ValueError('Invalid address stop')
        else:
            s=external(call['raw'],base.parts,INDEX,limit=36)
            key,field=head(SimpleNamespace(result=s)),'entry'
        original=shelf.lookup(key,field) if key else None
        if ((call['head'],call['field'],call['found'],call['evidence'])!=
                 (key,field,original is not None,page_digest(original))):
            raise ValueError('Wrong lookup result')
    elif not native:
        raise ValueError('Missing partner request')
    interrupted=original is not None and digest(original.head)==row['target']
    if (record['interrupted']!=interrupted or
           interrupted and page_digest(original)!=row['page']):
        raise ValueError('Illegal source intervention')
    retrieved={}
    for condition in CONDITIONS[mode]:
        stage=record['replies'][condition]
        varies=condition in ('exchanged','missing')
        off=condition in ('disabled','stock')
        if not interrupted and varies:
            if stage!={'reuse':'intact'}:
                raise ValueError('Recomputation of an unaffected reply')
            retrieved[condition]=retrieved['intact']
            continue
        page=original
        if off or condition=='missing':
            page=None
        if condition=='exchanged':
            page=shelf.lookup(row['donor'])
            if page_digest(page)!=row['donor_sha']:
                raise ValueError('Wrong donor')
        if native:
            ids=None if off or call is None else form
            prefix,mark=native_prefix(codec,question,ids,page)
            bank=Bank.empty().include(q.seen.folio).page(page,shelf)
            s=native_response(ch,stage,bank,prefix,mark,invalid_codec=codec if not off and call is None else None)
        elif off:
            s=external(stage,[question])
        else:
            pieces,bank=attach(base,q,shelf,page)
            n=len(bank.items)
            suffix=(f' or a contiguous range such as [G1-G{min(3,n)}] with the correct numbers'
                      if n>1 else '')
            system=GUIDE+('\n'+INSERT.format(ranges=suffix) if n else '')
            s=external(stage,pieces,system,bank)
        retrieved[condition]=dict(text=s.text or '',stop=s.stop,valid=s.valid_utf8,
                 page=page,head=key if not off else None,hit=interrupted and not off)
    return retrieved


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def lexemes(text):
    out=[]
    word=''
    for c in norm(text):
        if '\u3400'<=c<='\u9fff' or '\U00020000'<=c<='\U000323af' or not re.match(r'\w',c):
            if word:
                out.append(word)
                word=''
            if not c.isspace():
                out.append(c)
        else:
            word+=c
    return out+[word] if word else out


def compare(entry,i,item):
    u=entry['questions'][i]
    expected=norm(u['reference'])
    other=norm(entry['questions'][1-i]['reference'])
    clean=item['valid'] and item['stop']=='eos'
    text=norm(item['text']) if clean else ''
    head=item['head']
    present=item['page']
    names=[entry['head'],head] if head else [entry['head']]
    strict=any(text==norm(f.replace('@',n)) for a in EMPTY for f in a for n in names)
    x=lexemes(text)
    y=lexemes(expected)
    target_support=bool(present and expected in norm(present.text()))
    return dict(exact=int(text==expected),other=int(text==other),contains=int(expected in text),
        literal=int(clean and u['reference'].strip()==item['text'].strip()),
        answered=int(bool(text)),eos=int(item['stop']=='eos'),valid=int(item['valid']),
        control=int(item['stop']=='control'),cap=int(item['stop']=='cap'),
        malformed=int(item['stop']=='invalid_request'),correct_title=int(bool(head)
                 and normalized(head)==normalized(entry['head'])),request=int(head is not None),
        addressed=int(item['hit']),page=int(present is not None),support=int(target_support),
        refuse=int(strict),possible_refusal=int(strict or any(f in text for f in LOOSE)),
        f1=2*(Counter(x)&Counter(y)).total()/max(1,len(x)+len(y)))


def summary(scores,include):
    seq=[scores[j] for j in include]
    report=dict(n=len(seq))
    if seq:
        for name in seq[0]:
            vals=[r[name] for r in seq]
            report[name]=math.fsum(vals)/len(seq) if name=='f1' else sum(vals)
    return report


def stats(matrix,order):
    report={}
    outcomes={}
    for name,records in matrix.items():
        h=summary(records,[2*i+j for i in order for j in (0,1)])
        yes=np.array([records[2*i]['exact'] and records[2*i+1]['exact'] for i in order],dtype=int)
        addressed=[i for i in order if records[2*i]['addressed'] and records[2*i+1]['addressed']]
        h.update(heads=len(order),pairs=int(yes.sum()),both_addressed=len(addressed),
            pair_if_addressed=sum(records[2*i]['exact'] and records[2*i+1]['exact'] for i in addressed),
            interrupted_subset=summary(records,[2*i+j for i in order for j in (0,1)
                                       if records[2*i+j]['addressed']]))
        report[name]=h
        outcomes[name]=yes
    return report,outcomes


CONTRASTS=(('native','native_exchanged'),('native','native_missing'),('native','disabled'),
            ('combined','combined_exchanged'),('combined','combined_missing'),
            ('combined','stock'),('combined','native'))


def paired(units,vals):
    return intervals(units,{a+'-'+b:vals[a]-vals[b] for a,b in CONTRASTS},seed=SEED)


def report(items,matrix):
    n=len(items)
    order=list(range(n))
    assert all(len(v)==2*n for v in matrix.values()) and set(matrix)==set(ALL)
    total,results=stats(matrix,order)
    groups={}
    for group in CHOICES:
        used=[i for i,r in enumerate(items) if r['group']==group]
        if used:
            groups[group]=stats(matrix,used)[0]
    filt={'short':[],'long':[],'en':[],'zh':[]}
    for i,r in enumerate(items):
        for slot,q in enumerate(r['questions']):
            index=2*i+slot
            filt[q['language']].append(index)
            filt['short' if q['length']<=12 else 'long'].append(index)
    strata={tag:{k:summary(v,ii) for k,v in matrix.items()} for tag,ii in filt.items()}
    families=[r['family'] for r in items]
    pairs=paired(families,results)
    singles=paired([k for k in families for _ in (0,1)],
                   {k:np.array([x['exact'] for x in v]) for k,v in matrix.items()})
    return dict(total=total,groups=groups,by_target=strata,
                paired=pairs,individual=singles)


def part(division,items,basis,agent,qwen):
    ledger={k:[] for k in ALL}
    with reader(division) as db:
        agent.model.shelf=db
        try:
            for mode in ROUTES:
                name='native' if mode=='native' else 'combined'
                for r,y in zip(rows(items),emitted(mode,division,items),strict=True):
                    checked=inspect_one(mode,qwen,basis,agent,r,y)
                    i,j=r['id']
                    for cond,res in checked.items():
                        label=cond if cond in ('stock','disabled') else name if cond=='intact' else name+'_'+cond
                        ledger[label].append(compare(items[i],j,res))
        finally:
            agent.model.shelf=None
    return report(items,ledger)


def main(native,partner):
    torch.set_num_threads(1)
    t=time.monotonic()
    if RESULT.exists():
        raise FileExistsError('Earlier assessment present')
    a=validate('native',native)
    b=validate('with_partner',partner)
    assert a['spec']['package']==b['spec']['package']
    items=enrolled(ROSTER)
    agent,_=OpenModel.load(DEPLOY,expected=a['spec']['card'],with_shelf=False)
    qwen=VisualChannel(Alphabet.qwen(Spellings(agent.model.tiles)))
    try:
        outcomes={k:part(k,items[k],b['spec']['basis'],agent,qwen) for k in PARTS}
    finally:
        agent.close()
    held=outcomes['test']['paired']
    gate={name:all(held[name+'-'+name+'_'+c]['ci95'][0]>0 for c in ('exchanged','missing'))
                for name in ('native','combined')}
    gate['combined_over_stock']=held['combined-stock']['ci95'][0]>0
    write(RESULT,dict(roster=ROSTER,native=native,with_partner=partner,results=outcomes,
           qualified=gate,seed=SEED,draws=10000,seconds=time.monotonic()-t,
           invocation=os.environ.get('INVOCATION_ID'),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    for name,d in outcomes.items():
        print(name,[(k,v['exact'],v['pairs'],v['addressed']) for k,v in d['total'].items()])
    print('result',sha(RESULT),gate)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('native')
    parser.add_argument('with_partner')
    args=parser.parse_args()
    main(args.native,args.with_partner)
