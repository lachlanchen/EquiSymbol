"""Replay decisions before decoding sealed labels. Cluster by original problem."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from decimal import Decimal
import math
import os
import re
import resource
import string
import time
import unicodedata

import numpy as np

from radial.stream_codec import END,LIMIT,V
from research.stream_exam_kit import (read,write,sha,MINI,load_rows,native_codec,mini_codec)
from research.stream_reply_roster import GROUPS,CAPS,RAW_STIMULI,GOLD,confirm,inputs
from research.emit_stream_replies import (ARMS,REGISTERED,HERE,DECISION,SEALED,
                                      key,sets,path,protocol,verify,sources)
from research.native_transfer import chrf

REPORT=HERE/'result.json'
READING=('xquad','mlqa','grounded','paired')
MULTIPLE=('mlqa','grounded','paired')
NUMBER=re.compile(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?')
SEED=523102


def replay(arm,codec,request,response,cap):
    ids=response['ids']
    lp=response['logps']
    native=arm!=MINI
    terminal=END if native else codec.end
    crossed=native and ids and ids[-1]>=LIMIT and ids[-1]!=terminal
    stop='control' if crossed else 'eos' if ids and ids[-1]==terminal else 'cap'
    toks=ids if stop=='cap' else ids[:-1]
    if (len(ids)>cap or not ids or len(ids)!=len(lp) or terminal in toks or
            (stop=='cap' and len(ids)!=cap) or
            any(type(i)!=int or i<0 or i>=(V if native else len(codec.tokenizer)) for i in ids)
            or any(not math.isfinite(v) or v>1e-5 for v in lp)
            or (native and any(t>=LIMIT for t in toks))):
        raise ValueError('Invalid chain of free decisions')
    try:
        answer=codec.decode(toks)
        clean=native or '\ufffd' not in answer
    except UnicodeError:
        clean=False
        answer=codec.decode(toks,errors='replace')
    if (response['text'],response['valid_utf8'],response['stop'])!=(answer,clean,stop):
        raise ValueError('Raw reply does not decode as reported')
    if arm=='address':
        trace=response['trace']
        for k,v,g in zip(ids,lp,trace,strict=True):
            pos=g['address']
            if (g['unconstrained']!=k or g['token']!=k or g['logp']!=v or
                   not 0<=g['gate']<=1 or not 0<=g['copy_share']<=1 or
                   not 0<=g['address_share']<=min(1,g['copy_share']+1e-5) or
                   (pos==-1 and g['copy_share']!=0) or
                   (pos!=-1 and not (0<=pos<len(request) and request[pos]==k and k<LIMIT))):
                raise ValueError('Broken feedback or source record')
        return trace[:len(toks)]
    return []


def recover(arm,g,h,head,codec):
    data=inputs(head,g,key(arm))
    ids=path(arm,g)
    out=[]
    actions=0
    events=Counter()
    for r,j in zip(load_rows(ids[0],h['rows']),data,strict=True):
        if (j['id'],j['lost'])!=(r['id'],r['lost']):
            raise ValueError('Altered request')
        ans=r['response']
        trace=replay(arm,codec,j['prompt'],ans,CAPS[g])
        actions+=len(ans['ids'])
        events[ans['stop']]+=1
        out.append(dict(id=r['id'],lost=j['lost'],stop=ans['stop'],valid=ans['valid_utf8'],
              text=ans['text'].strip() if ans['valid_utf8'] else '',steps=len(ans['ids']),
              actions=len(trace),gate=math.fsum(t['gate'] for t in trace),
              copy=math.fsum(t['copy_share'] for t in trace),
              primary=math.fsum(t['address_share'] for t in trace),
              majority=sum(t['copy_share']>.5 for t in trace)))
    if actions!=h['decisions']:
        raise ValueError('Decision count changed')
    return out,dict(decisions=actions,items=len(out),stops=events)


def authenticate(pin):
    if not pin or sha(SEALED)!=pin:
        raise ValueError('External seal required')
    r=read(SEALED)
    bound=sources()
    header=confirm(REGISTERED)
    selection=read(DECISION)
    if (r['roster']!=REGISTERED or r['decision']!=sha(DECISION) or
           r['sources']!=bound or r['chosen']!=selection['selected'] or
           set(r['records'])!=set(ARMS)):
        raise ValueError('Invalid assay')
    codec={MINI:mini_codec(),'native':native_codec()}
    samples={}
    evidence={}
    for arm in ARMS:
        if arm==MINI:
            digest=header['mini_sha']
        elif arm=='corpus':
            digest=read(HERE.parents[1]/'pretrain/result.json')['selected']['weights']
        else:
            digest=selection['arms']['address' if arm=='disabled' else arm]['weights']
        samples[arm]={}
        evidence[arm]={}
        if set(r['records'][arm])!=set(sets(arm)):
            raise ValueError('Incomplete collection')
        for g in sets(arm):
            file=path(arm,g)[2]
            if sha(file)!=r['records'][arm][g]:
                raise ValueError('Receipt mismatch')
            info=read(file)
            if info['system']['label']!=arm or info['system']['weights']!=digest:
                raise ValueError('Unrecognized model')
            verify(info,protocol(header,arm,g,r['decision']),bound,info['system'])
            trials,e=recover(arm,g,info,header,codec[MINI if arm==MINI else 'native'])
            samples[arm][g]=trials
            evidence[arm][g]=e
    return samples,header,r['chosen'],evidence


def labels(head):
    grouped=defaultdict(list)
    q=load_rows(RAW_STIMULI,head['questions'])
    a=load_rows(GOLD,head['truth'])
    for prompt,key in zip(q,a,strict=True):
        if any(prompt[k]!=v for k,v in key.items() if k!='answers'):
            raise ValueError('Reference mismatch')
        grouped[prompt['task']].append({**prompt,**key})
    if sum(map(len,grouped.values()))!=head['total']:
        raise ValueError('Missing labels')
    return grouped


def reading_tokens(s,language):
    chars=''.join(c for c in s.lower() if c not in string.punctuation
                      and not unicodedata.category(c).startswith('P'))
    if language=='en':
        return re.sub(r'\b(?:the|a|an)\b',' ',chars).split()
    if language=='zh':
        return re.sub(r'([\u4e00-\u9fa5])',r' \1 ',chars).split()
    raise ValueError(language)


def read_score(answer,refs,lang):
    guess=reading_tokens(answer,lang)
    goals=[reading_tokens(a,lang) for a in refs]
    if not guess:
        return 0,0.
    exact=int(guess in goals)
    bag=Counter(guess)
    f1=max(2*(bag&Counter(t)).total()/(len(guess)+len(t)) for t in goals)
    return exact,f1


def number(s):
    text=unicodedata.normalize('NFKC',s).strip()
    return Decimal(text.replace(',','')) if NUMBER.fullmatch(text) else None


def judge(prompt,response,other=None):
    if prompt['id']!=response['id']:
        raise ValueError('Wrong observation')
    ok=response['stop']=='eos' and response['valid']
    text=response['text']
    raw=prompt['answers']
    lang=prompt['language']
    task=prompt['task']
    result=dict(eos=int(response['stop']=='eos'),valid=int(response['valid']),
         cap=int(response['stop']=='cap'),control=int(response['stop']=='control'),
         nonempty=int(bool(text)),truncated=int(response['lost']>0))
    if task in READING:
        yes,f1=read_score(text,raw,lang)
        result.update(exact=int(ok)*yes,literal=int(ok and any(text==a.strip() for a in raw)),
              f1=f1*ok,content_f1=f1,unstopped_exact=yes,
              extract=int(ok and bool(text) and text in prompt['source']))
    elif task=='numbers':
        result.update(exact=int(ok and text==raw[0]),numeric=int(ok and text.isascii() and text.isdigit()))
    elif task=='mgsm':
        ref=number(raw[0])
        if ref is None:
            raise ValueError('Missing numeric reference')
        num=number(text)
        result.update(numeric=int(ok and num is not None),exact=int(ok and num==ref),
              numeric_content=int(num is not None),correct_content=int(num==ref))
    elif task=='translate':
        own=chrf(text,raw[0])
        wrong=chrf(text,other)
        result.update(chrf=own,wrong=wrong,delta=own-wrong,exact=int(ok and text==raw[0].strip()))
    else:
        raise ValueError(task)
    return result


def intervals(groups,values,n=10000,seed=SEED):
    """Paired clusters. Fractional translation and reading scores stay floating point."""
    tasks=list(values)
    a=np.asarray([values[k] for k in tasks],dtype=np.float64).T
    groups=[str(g) for g in groups]
    unique,g=np.unique(groups,return_inverse=True)
    u=len(unique)
    if not u or not tasks or a.shape!=(len(g),len(tasks)) or not np.isfinite(a).all():
        raise ValueError('Empty paired contrast or invalid value')
    denom=np.bincount(g)
    sums=np.stack([np.bincount(g,weights=x) for x in a.T],1)
    rng=np.random.Generator(np.random.PCG64(seed))
    blocks=[]
    for lo in range(0,n,128):
        draws=rng.integers(0,u,size=(min(n-lo,128),u))
        # identical draws for every arm contrast
        blocks.append(sums[draws].sum(1)/denom[draws].sum(1)[:,None])
    bounds=np.percentile(np.concatenate(blocks),[2.5,97.5],axis=0)
    return {k:dict(mean=float(a[:,j].mean()),ci95=bounds[:,j].tolist(),n=len(g),units=u,
             gains=int((a[:,j]>0).sum()),losses=int((a[:,j]<0).sum())) for j,k in enumerate(tasks)}


def contrasts(v,chosen):
    out={'selected-mini':v[chosen]-v[MINI],
         'address-ordinary':v['address']-v['ordinary'],
         'address-disabled':v['address']-v['disabled']}
    if 'corpus' in v:
        out['selected-corpus']=v[chosen]-v['corpus']
    return out


def address_summary(records):
    total=sum(z['actions'] for z in records)
    if not total:
        return dict(symbols=0)
    return dict(symbols=total,mean_gate=math.fsum(z['gate'] for z in records)/total,
             mean_copy=math.fsum(z['copy'] for z in records)/total,
             mean_top_position=math.fsum(z['primary'] for z in records)/total,
             majority=sum(z['majority'] for z in records))


def both(rows,values):
    parts=defaultdict(list)
    for row,val in zip(rows,values,strict=True):
        parts[row['unit']].append((row['slot'],val))
    if not parts or any(sorted(j for j,w in p)!=[0,1] for p in parts.values()):
        raise ValueError('Wrong slots for a paired reading')
    return np.array([int(all(v for j,v in p)) for p in parts.values()],dtype=np.int64)


def evaluate_group(task,entries,replies,chosen):
    # Here all rows are already restricted to one language, mode and collection.
    n=len(entries)
    units=[v['unit'] for v in entries]
    summary={}
    arrays={}
    for arm,values in replies.items():
        outcome=[judge(r,y,entries[(i+1)%n]['answers'][0]) for i,(r,y) in
                              enumerate(zip(entries,values,strict=True))]
        scalars={k:np.asarray([x[k] for x in outcome]) for k in outcome[0]}
        stats={k:float(v.mean()) if v.dtype.kind=='f' else int(v.sum()) for k,v in scalars.items()}
        if task in MULTIPLE:
            scalars['both']=both(entries,scalars['exact'])
            stats['both']=int(scalars['both'].sum())
        if arm=='address':
            stats['addresses']=address_summary(values)
        summary[arm]=stats
        arrays[arm]=scalars
    comparisons={}
    for k in ['exact']+(['f1'] if task in READING else [])+(['chrf'] if task=='translate' else []):
        contrasts_here=contrasts({arm:z[k] for arm,z in arrays.items()},chosen)
        if k=='chrf':
            contrasts_here.update({arm+'-rotated':v['delta'] for arm,v in arrays.items()})
        comparisons[k]=intervals(units,contrasts_here)
    if task in MULTIPLE:
        ids=list(dict.fromkeys(units))
        comparisons['both']=intervals(ids,contrasts({k:v['both'] for k,v in arrays.items()},chosen))
    return dict(n=n,units=len(set(units)),arms=summary,comparisons=comparisons),arrays


def breakdown(task,entries,replies,selected):
    clusters=defaultdict(list)
    for i,e in enumerate(entries):
        fields=[e['language']]
        if task=='translate':
            fields.append(e['origin'])
        if task in MULTIPLE:
            fields.append(e['mode'])
        clusters['/'.join(fields)].append(i)
        if task=='grounded':
            clusters[e['language']+'/'+e['origin']+'/'+e['mode']].append(i)
        if task=='numbers':
            clusters['/'.join((e['language'],e['op'],e['band']))].append(i)
    summaries={}
    raw={}
    for tag,idx in clusters.items():
        rows=[entries[i] for i in idx]
        sub={k:[values[j] for j in idx] for k,values in replies.items()}
        res,scores=evaluate_group(task,rows,sub,selected)
        summaries[tag]=res
        raw[tag]=scores
    if task in MULTIPLE:
        for tag in list(clusters):
            if not tag.endswith('/intact'):
                continue
            other=tag.removesuffix('/intact')+'/exchanged'
            paired=lambda k:[(entries[i]['unit'],entries[i]['slot']) for i in clusters[k]]
            if paired(tag)!=paired(other):
                raise ValueError('Donor assignment has reordered responses')
            units=[u for u,_ in paired(tag)]
            delta={}
            for name in ('exact','both','f1'):
                u=list(dict.fromkeys(units)) if name=='both' else units
                delta[name]=intervals(u,{arm:raw[tag][arm][name]-raw[other][arm][name] for arm in replies})
            summaries[tag]['intact_minus_exchange']=delta
    if task in ('mgsm','numbers'):
        labels=lambda lang:[entries[i]['unit'] for i in clusters[lang]]
        if labels('en')!=labels('zh'):
            raise ValueError('Questions no longer aligned')
        metric={k:raw['en'][k]['exact']*raw['zh'][k]['exact'] for k in replies}
        summaries['bilingual']=dict(n=len(labels('en')),both={k:int(v.sum()) for k,v in metric.items()},
                      comparisons=intervals(labels('en'),contrasts(metric,selected)))
    return summaries


def main(external):
    start=time.monotonic()
    if REPORT.exists():
        raise FileExistsError('Retain prior assessment')
    samples,header,chosen,checked=authenticate(external)
    print('validated before reference access',sum(u['items'] for arm in checked.values() for u in arm.values()))
    prompts=labels(header)
    groups={}
    for task in GROUPS:
        responses={arm:v[task] for arm,v in samples.items() if task in v}
        answers=breakdown(task,prompts[task],responses,chosen)
        groups[task]=answers
        print(task,[(k,h['arms'][chosen].get('chrf',h['arms'][chosen]['exact']))
                 for k,h in answers.items() if k!='bilingual' and k.count('/')<=1])
    primary={lang:groups['mlqa'][lang+'/intact']['comparisons']['both']['address-ordinary']
              for lang in ('en','zh')}
    write(REPORT,dict(freeze=external,chosen=chosen,primary=primary,
             supported=all(p['ci95'][0]>0 for p in primary.values()),
             sets=groups,checked=checked,draws=10000,pcg64=SEED,seconds=time.monotonic()-start,
             peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             invocation=os.environ.get('INVOCATION_ID')))
    print('primary',primary,'report',sha(REPORT))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('freeze')
    main(p.parse_args().freeze)
