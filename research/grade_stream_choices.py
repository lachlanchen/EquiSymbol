"""Authenticate all observations before joining references. Group-resampled intervals."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import math
import time
import resource
import os

import numpy as np
from research.stream_exam_kit import (MINI,sha,read,write,load_rows,native_codec,mini_codec,PRIVATE)
from research.stream_choice_roster import (COUNTS,GOLD,ALPH,confirm,requests,bank,LIMIT)
from research.emit_stream_choices import (ARMS,PANEL,TEMP,ROSTER,DECISION,SEALED,
                                         signature,paths,verify,plan)
from radial.stream_codec import END,LIMIT as WORDS


REPORT=PANEL/'result.json'


def authenticate(external):
    if not external or external!=sha(SEALED):
        raise ValueError('Need an external answer seal')
    seal=read(SEALED)
    header=confirm(ROSTER)
    src=plan()
    choice=read(DECISION)
    if (seal['sources']!=src or seal['roster']!=ROSTER or seal['decision']!=sha(DECISION)
            or seal['chosen']!=choice['selected'] or set(seal['records'])!=set(ARMS)):
        raise ValueError('Changed implementation or selection')
    bound={}
    for arm in ARMS:
        weights=None
        for key in COUNTS:
            a,p=paths(arm,key)
            if sha(p)!=seal['records'][arm][key]:
                raise ValueError('Changed task receipt')
            obs=read(p)
            info=obs['system']
            if info['label']!=arm:
                raise ValueError('Changed model')
            if arm==MINI:
                expected=header['mini_sha']
            elif arm=='corpus':
                expected=read(PANEL.parents[1]/'pretrain/result.json')['selected']['weights']
            else:
                expected=choice['arms']['address' if arm=='disabled' else arm]['weights']
            if (info['weights']!=expected or (weights is not None and weights!=expected)
                   or sha(TEMP/(a.stem+'.audit.json'))!=obs['sampling']):
                raise ValueError('Wrong weights or replay evidence')
            verify(obs,signature(header,arm,key,choice['selected'],seal['decision']),src,info)
            weights=expected
            bound[(arm,key)]=obs
    return bound,header,choice['selected']


def sample(groups,values,seed=523101,n=10000):
    """Rows with the same source travel together. Denominator varies with group sizes."""
    unique,g=np.unique(groups,return_inverse=True)
    z=np.asarray(values,dtype='f8')
    if len(unique)==0 or z.ndim!=2 or z.shape[0]!=len(groups):
        raise ValueError('Need paired observations')
    sizes=np.bincount(g).astype(np.int64)
    sums=np.stack([np.bincount(g,weights=t) for t in z.T],1)
    sums=sums.astype('i4')
    rng=np.random.default_rng(seed)
    out=[]
    for i in range(0,n,100):
        idx=rng.integers(len(unique),size=(min(n-i,100),len(unique)))
        out.append(sums[idx].sum(1)/sizes[idx].sum(1)[:,None])
    results=np.concatenate(out)
    return [dict(mean=float(m),ci95=pair.tolist(),groups=len(unique))
            for m,pair in zip(z.mean(0),np.percentile(results,[2.5,97.5],axis=0).T)]


def prefer(nats,lengths):
    x=np.array(nats,dtype='f8')
    if (x.shape!=(len(lengths),) or not np.isfinite(x).all() or np.min(x)<0 or min(lengths)<1):
        raise ValueError('Bad candidate scores')
    return [int(np.argmin(q)) for q in (x,x/lengths)], [
         float(v[1]-v[0]) for q in (x,x/lengths) for v in [np.sort(q)]]


def decode(codec,arm,response):
    ids=response['ids']
    if not 1<=len(ids)<=LIMIT or len(response['logps'])!=len(ids) or not all(
         math.isfinite(x) for x in response['logps']):
        raise ValueError('Missing free decisions')
    if arm==MINI:
        terminal=codec.end
        censored=False
    else:
        terminal=END
        censored=ids[-1]>=WORDS and ids[-1]!=terminal
        assert all(k<WORDS for k in ids[:-1])
    assert terminal not in ids[:-1]
    event='control' if censored else 'eos' if ids[-1]==terminal else 'cap'
    if event=='cap' and len(ids)!=LIMIT:
        raise ValueError('Early truncation')
    observed=ids if event=='cap' else ids[:-1]
    try:
        guess=codec.decode(observed)
        valid=arm!=MINI or '\ufffd' not in guess
    except UnicodeError:
        guess,valid=codec.decode(observed,errors='replace'),False
    assert (event,guess,valid)==(response['stop'],response['text'],response['valid_utf8'])
    return guess.strip() if valid and event=='eos' else ''


def letter(guess,n,shift):
    if len(guess)!=1 or guess not in ALPH[:n]:
        return -1,-1
    i=ALPH.index(guess)
    return i,(i+shift)%n


def grade(rows,data,answers,arm,codec,kind):
    if len(rows)!=len(data) or len(data)!=len(answers):
        raise ValueError('Partial task')
    a=Counter()
    signals={}
    flags=[]
    for row,d,ans in zip(rows,data,answers):
        if (row['collection'],row['index'])!=(ans['collection'],ans['index']):
            raise ValueError('Request mismatch')
        flags.append(d['removed'])
        correct=ans['keys']
        n=ans['n']
        a['questions']+=1
        if kind['plain']:
            ids,diff=prefer(row['nats'],ans['lengths'])
            for p,i,delta in zip(('score','norm'),ids,diff):
                a[p+'_tied']+=int(delta==0)
                a[p+'_close']+=int(delta<.001)
                a[p+'_first']+=int(i==0)
                hit=int(i in correct)
                a[p]+=hit
                signals.setdefault(p,[]).append(hit)
        latest=None
        for j,name in enumerate(('letter','rotated')):
            if not kind[name]:
                continue
            r=row[name]
            i,u=letter(decode(codec,arm,r),n,j)
            hit=int(u in correct)
            signals.setdefault(name,[]).append(hit)
            a[name]+=hit
            a[name+'_first']+=int(i==0)
            a[name+'_emitted']+=int(i>=0)
            a[name+'_'+r['stop']]+=1
            if latest is not None:
                k,v,h=latest
                a['both_valid']+=int(i>=0 and k>=0)
                a['changed_letter']+=int(i!=k)
                a['changed_choice']+=int(u!=v)
                a['changed_choice_both_valid']+=int(u>=0 and v>=0 and u!=v)
                a['both_correct']+=int(h and hit)
                signals.setdefault('both',[]).append(int(h and hit))
            latest=(i,u,hit)
    return dict(a),{k:np.array(v) for k,v in signals.items()},np.asarray(flags)


def analyze(key,stats,signals,lost,truth,chosen):
    typical='score' if key=='boolq' else 'norm'
    u=signals[chosen]
    e=signals[MINI]
    contrasts={
      'corpus-mini':signals['corpus'][typical]-e[typical],
      'selected-corpus':u[typical]-signals['corpus'][typical],
      'selected-mini':u['letter']-e['letter'],
      'selected-ordinary':u['letter']-signals['ordinary']['letter'],
      'address-ordinary':signals['address']['letter']-signals['ordinary']['letter'],
      'address-disabled':signals['address']['letter']-signals['disabled']['letter'],
      'selected-mini-both':u['both']-e['both'],
      'selected-rotation':u['letter']-u['rotated'],
      'mini-rotation':e['letter']-e['rotated']}
    groups=[t['group'] for t in truth]
    diffs=sample(groups,np.stack(list(contrasts.values()),1))
    for v,d in zip(contrasts.values(),diffs):
        d.update(gains=int((v>0).sum()),losses=int((v<0).sum()))
    common={}
    for j,metric in enumerate((typical,'letter','rotated')):
        keep=((lost['native'][:,j]==0)&(lost[MINI][:,j]==0))
        common[metric]=dict(n=int(keep.sum()),hits={
            k:int(g[metric][keep].sum()) for k,g in signals.items() if metric in g})
    return dict(collection=key,counts=stats,n=len(truth),groups=len(set(groups)),primary=typical,
          comparisons=dict(zip(contrasts,diffs)),common=common,
          chance=sum(len(a['keys'])/a['n'] for a in truth)/len(truth),
          first=sum(0 in a['keys'] for a in truth))


def main(pin):
    start=time.monotonic()
    if REPORT.exists():
        raise FileExistsError('Preserve original assessment')
    receipts,header,winner=authenticate(pin)
    labels=list(load_rows(GOLD,header['truth']))
    codecs={'native':native_codec(),MINI:mini_codec()}
    trials={}
    pos=0
    for key,n in COUNTS.items():
        gold=labels[pos:pos+n]
        pos+=n
        if [c.labels() for c in bank(key)]!=gold:
            raise ValueError('Original test file changed')
        queries={k:requests(header,k,key) for k in codecs}
        stats={}
        outcomes={}
        lost={}
        for arm in ARMS:
            obs=receipts[arm,key]
            items=list(load_rows(paths(arm,key)[0],obs['rows']))
            src=MINI if arm==MINI else 'native'
            a,t,dropped=grade(items,queries[src],gold,arm,codecs[src],obs['request']['protocol'])
            stats[arm]=a
            outcomes[arm]=t
            lost[src]=dropped
        result=analyze(key,stats,outcomes,lost,gold,winner)
        trials[key]=result
        print(key,n,result['primary'],{k:stats[k].get('letter') for k in ARMS})
    assert pos==len(labels)
    means={}
    for arm in ARMS:
        means[arm]={}
        for kind in ('letter','rotated','both_correct','continuation'):
            rates=[d['counts'][arm][d['primary'] if kind=='continuation' else kind]/d['n']
                 for d in trials.values() if (d['primary'] if kind=='continuation' else kind) in d['counts'][arm]]
            if rates:
                assert len(rates)==len(COUNTS)
                means[arm][kind]=sum(rates)/len(rates)
    write(REPORT,dict(freeze=pin,chosen=winner,collections=trials,unweighted=means,
        seconds=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        invocation=os.environ.get('INVOCATION_ID')))
    print('graded',sha(REPORT),means)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('freeze')
    main(parser.parse_args().freeze)
