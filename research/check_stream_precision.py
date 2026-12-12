"""Matched storage, latency and quality measurements with the same set of contexts."""
import argparse
import gc
import os
import resource
import subprocess
import time
from statistics import median
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_codec import StreamCodec,START
from radial.stream_decoding import Decoder
from radial.stream_precision import PackedLM,PackedDecoder,Dot,Packed,FLAG,TYPES
from radial.stream_slim import array_hash
from research.check_stream_slim import load,sample
from research.stream_legend import EVIDENCE,ROOT,ASSETS,sha,read,write
from research.stream_mixture import BASE,PUBLIC,SOURCES

ART=EVIDENCE/'precision'
TEMP=ROOT/'precision'
CASES=EVIDENCE/'preview/result.json'
ARMS=('float',*TYPES)
CLOCK=time.perf_counter


def bind():
    paths=(EVIDENCE/'precision-plan.md','research/check_stream_slim.py','radial/stream_precision.py',
           'radial/cpu/stream_dot.cpp','radial/cpu/stream_dot.inc','tests/test_stream_precision.py',
           'radial/stream_decoding.py','research/check_stream_precision.py',
           ASSETS/'bytes.json',CASES,PUBLIC/'mixture.json',PUBLIC/'initial.json')
    assert all(sha(k)==v for k,v in read(PUBLIC/'initial.json')['pins'].items())
    return {str(k):sha(k) for k in paths}


def scored(d,groups,ref=None):
    observations=[]
    decisions={}
    per={}
    def stats(t):
        return dict(n=len(t),nll=float(t[:,0].double().mean()),right=int(t[:,1].sum()),
                    agreement=float(t[:,2].double().mean()),same=int(t[:,2].sum()))
    def parts(t):
        return dict(total=stats(t),tail=stats(t[t[:,3].bool()]))
    t0=CLOCK()
    for name,seq in groups.items():
        toks=seq[:,1:]
        scores=[]
        winners=[]
        for chunk in seq.split(1):
            h=d.hidden(chunk[:,:-1],{})
            logits=d.readout(h)
            nxt=chunk[:,1:]
            neglog=F.cross_entropy(logits.flatten(0,1),nxt.flatten(),reduction='none')
            assert torch.isfinite(neglog).all()
            scores.append(neglog.clone())
            winners.append(logits.argmax(-1))
            del logits
        choices=torch.cat(winners)
        decisions[name]=choices.clone()
        old=ref[name] if ref is not None else choices
        rare=d.model.dic.unpack[toks]>=(d.model.cfg.vocabulary-d.model.cfg.tail)
        t=torch.stack((torch.cat(scores),(choices==toks).flatten(),(old==choices).flatten(),
                       rare.flatten()),-1)
        per[name]=dict(**parts(t),winners=array_hash(choices))
        observations.append(t)
    return dict(**parts(torch.cat(observations)),sources=per,seconds=CLOCK()-t0),decisions


def paired(v,ref):
    rng=np.random.default_rng(418912)
    draw=rng.integers(len(SOURCES),size=(10000,len(SOURCES)))
    result={}
    for group in ('total','tail'):
        result[group]={}
        for metric in ('nll','right','agreement'):
            def get(m,s):
                entry=m['sources'][s][group]
                return entry[metric]/(entry['n'] if metric=='right' else 1.)
            delta=np.array([get(v,s)-get(ref,s) for s in SOURCES])
            result[group][metric]=dict(mean=float(delta.mean()),max=float(delta.max()),
                ci=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
    return result


def cached(d,seq,uncached):
    cache={}
    batch=seq[0:1]
    prefix=batch[:,:128]
    steps=list(batch[:,128:160].split(1,dim=1))
    t=CLOCK()
    z=d.readout(d.hidden(prefix,cache)[:,-1])
    first=z.argmax(-1).item()
    a=CLOCK()-t
    t=CLOCK()
    greedy=[]
    for x in steps:
        logits=d.readout(d.hidden(x,cache)[:,-1])
        greedy.append(logits.argmax(-1).item())
    b=CLOCK()-t
    actual=[first,*greedy]
    expected=uncached[0,127:160].tolist()
    return dict(first=a,remaining=b,results=actual,
                disagreements=[i for i,(p,q) in enumerate(zip(actual,expected,strict=True)) if p!=q])


def benchmark(decoders,groups,choices):
    events={k:[] for k in ARMS}
    for name in ARMS:
        first=SOURCES[0]
        cached(decoders[name],groups[first],choices[name][first])
    for j in range(3):
        for a in ARMS:
            events[a].append({})
        for k,s in enumerate(SOURCES):
            for t in range(len(ARMS)):
                a=ARMS[(k+j+t)%len(ARMS)]
                events[a][j][s]=cached(decoders[a],groups[s],choices[a][s])
        print('clock',j,[round(sum(z['remaining'] for z in events[a][j].values()),2) for a in ARMS])
    def summary(arm):
        first=[sum(z['first'] for z in p.values()) for p in arm]
        late=[sum(z['remaining'] for z in p.values()) for p in arm]
        assert all(all(p[s]['results']==arm[0][s]['results'] for s in p) for p in arm)
        return dict(passes=arm,first=first,remaining=late,cache_mismatch=sum(
            len(t['disagreements']) for t in arm[0].values()),rates=dict(prefill=128*len(SOURCES)/median(first),
            decode=32*len(SOURCES)/median(late)))
    return {a:summary(r) for a,r in events.items()}


def examples(decoder):
    group=[]
    for record in read(CASES)['cases']:
        prompt=[START,*record['typed']['symbols']]
        result=decoder.generate(prompt,limit=32)
        group.append(dict(prompt=prompt,ids=result.ids,text=result.text,utf8=result.valid_utf8,stop=result.stop,
                          scores=[s.logp for s in result.trace]))
    return group


def diagnostic(plain,packed,x):
    # Evidence for a possible successor: isolated activation error at each
    # real layer on the first ordinary prompt, with float history throughout.
    result={}
    targets=dict(packed.named_modules())
    def hook(name):
        def compare(module,inputs,out):
            pred=targets[name](inputs[0])
            result[name]=dict(max=float((pred-out).abs().max()),
                            relative=float((pred-out).norm()/out.norm().clamp_min(1.e-20)))
        return compare
    hooks=[m.register_forward_hook(hook(name)) for name,m in plain.named_modules()
           if name in targets and isinstance(targets[name],Packed)]
    try:
        plain.states(x)
    finally:
        for h in hooks: h.remove()
    assert len(result)==len(plain.layers)*4
    return result


def choose(earlier,later):
    assert earlier['bindings']==later['bindings'] and earlier['addresses']==later['addresses']
    checks={}
    for a in TYPES:
        ok=[]
        for exp in (earlier,later):
            arm=exp['results'][a]
            ok.append(dict(step=exp['step'],size=arm['ratio']<=.31,
                     loss=arm['delta']['total']['nll']['mean']<=.02 and arm['delta']['total']['nll']['max']<=.05,
                     agreement=arm['total']['agreement']>=.92,speed=arm['acceleration']>=1.25))
        checks[a]=dict(tests=ok,passes=all(all(x[k] for k in ('loss','agreement','size','speed')) for x in ok))
    eligible=[a for a in TYPES if checks[a]['passes']]
    return dict(checks=checks,selected=min(eligible,key=lambda a:later['results'][a]['ratio']) if eligible else 'float')


@torch.inference_mode()
def run(step):
    dest=ART/f'{step}.json'
    if dest.exists():
        raise FileExistsError(dest)
    start=CLOCK()
    if 10 in os.sched_getaffinity(0):
        os.sched_setaffinity(0,{10})
    assert not torch.cuda.is_available() and torch.get_num_threads()==1
    pins=bind()
    dot=Dot()
    codec=StreamCodec.load(ASSETS/'bytes.json')
    model,weight=load(step)
    data,addresses=sample()
    dev=data['dev']
    path=BASE/'checkpoints'/f'language-{step:06}.safetensors'
    assert sha(path)==weight
    decoders={'float':Decoder(model,codec,compact=True)}
    results={'float':dict(bytes=path.stat().st_size,sha256=weight,ratio=1)}
    TEMP.mkdir(exist_ok=True)
    for mode in TYPES:
        t=CLOCK()
        obj=PackedLM(model.cfg,mode,dot,model)
        packed=TEMP/f'{step}-{mode}.safetensors'
        obj.save(packed)
        sig=sha(packed)
        del obj
        gc.collect()
        restored=PackedLM.restore(packed,sig,dot)
        decoders[mode]=PackedDecoder(restored,codec)
        results[mode]=dict(bytes=packed.stat().st_size,sha256=sig,
                    ratio=packed.stat().st_size/path.stat().st_size,prep=CLOCK()-t,
                    layers=diagnostic(model,restored,dev[SOURCES[0]][:1,:128]))
        print(mode,'stored',packed.stat().st_size,'time',round(CLOCK()-start,1))
    choices={}
    for mode,decoder in decoders.items():
        view,choices[mode]=scored(decoder,dev,choices.get('float'))
        arm=results[mode]
        arm.update(view,examples=examples(decoder))
        arm['delta']=paired(arm,results['float'])
        print(mode,arm['total'],arm['delta']['total']['nll'],round(CLOCK()-start,1))
    times=benchmark(decoders,dev,choices)
    for a in ARMS:
        results[a]['clock']=times[a]
        results[a]['acceleration']=times[a]['rates']['decode']/times['float']['rates']['decode']
    assert bind()==pins
    record=dict(step=step,bindings=pins,addresses=addresses,results=results,
        compiled=dict(compiler=subprocess.check_output(['g++','--version']).decode().splitlines()[0],
                      flags=FLAG,library=dot.sha256,cpu=dot.backend,affinity=sorted(os.sched_getaffinity(0))),
        run=os.getenv('INVOCATION_ID'),seconds=CLOCK()-start,peak_kib=resource.getrusage(0).ru_maxrss)
    write(dest,record)
    if step==32768:
        prev=ART/'8192.json'
        out=choose(read(prev),read(dest))
        write(ART/'decision.json',dict(**out,inputs={str(f):sha(f) for f in (prev,dest)}))
        print('selected',out['selected'])
    print('sealed',sha(dest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int,choices=(8192,32768))
    run(p.parse_args().step)
