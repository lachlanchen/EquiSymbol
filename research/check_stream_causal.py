"""Isolate two sources of CPU batch-shape dependence on authentic histories."""
from __future__ import annotations

import argparse
from collections import Counter
import os
import resource
import time

import torch

from radial.stream_codec import StreamCodec
from radial.stream_causal import Causal,ConsistentDecoder
from radial.stream_decoding import Decoder
from radial.stream_precision import Dot,PackedLM
from research.check_stream_precision import TEMP,ART,ARMS,benchmark,scored,paired,examples
from research.check_stream_slim import load,sample
from research.stream_legend import ASSETS,EVIDENCE,sha,read,write

PLAN=EVIDENCE/'precision-causal-plan.md'
OUT=ART/'causal'
MODES=dict(original=(False,False),projection=(True,False),
           attention=(False,True),combined=(True,True))


def exact(d,series):
    # Full-then-cached on fixed inputs. Compare the complete score vectors.
    rows={}
    total=Counter()
    stages=Counter()
    maxdiff=0
    for label,ids in series.items():
        example=ids[:1]
        full={}
        def remember(key,v):
            full[key]=v[:,127:160].clone()
        gold=d.readout(d.hidden(example[:,:512],{},trace=remember))[:,127:160].contiguous()
        trace={}
        def save(key,v):
            trace.setdefault(key,[]).append(v[:,-1:].clone())
        state={}
        z=d.readout(d.hidden(example[:,:128],state,trace=save)[:,-1:])
        t=[d.readout(d.hidden(p,state,trace=save)) for p in example[:,128:160].split(1,dim=1)]
        observed=torch.cat([z,*t],dim=1)
        old=gold.argmax(-1)
        new=observed.argmax(-1)
        elements=(gold.view(torch.int32)!=observed.view(torch.int32))
        err=float((gold-observed).abs().max())
        maxdiff=max(err,maxdiff)
        spots=int((old!=new).sum())
        route={}
        for stage,v in full.items():
            actual=torch.cat(trace[stage],dim=1)
            different=(v.view(torch.int32)!=actual.view(torch.int32))
            route[stage]=dict(changed=int(different.sum()),delta=float((v-actual).abs().max()))
        first=next((k for k in full if route[k]['changed']),None)
        stages[first or ('readout' if elements.any() else 'agree')]+=1
        counts=dict(positions=old.numel(),changed=spots,scores=elements.numel(),
                    affected=int(elements.sum()),divergent=int(elements.any(-1).sum()))
        total.update(counts)
        rows[label]=dict(**counts,original=old[0].tolist(),cached=new[0].tolist(),
                    stages=route,first=first,maximum=err)
    return dict(total=total,first=stages,max_difference=maxdiff,rows=rows)


@torch.inference_mode()
def run(step):
    t0=time.perf_counter()
    if 10 in os.sched_getaffinity(0):
        os.sched_setaffinity(0,{10})
    out=OUT/f'{step}.json'
    if out.exists():
        raise FileExistsError(out)
    parent=ART/out.name
    r=read(parent)
    inputs={str(x):sha(x) for x in (PLAN,parent,'radial/stream_causal.py','radial/cpu/stream_causal.cpp',
             'research/check_stream_causal.py','tests/test_stream_causal.py')}
    assert all(sha(k)==v for k,v in r['bindings'].items())
    assert not torch.cuda.is_available() and torch.get_num_threads()==1
    dot=Dot()
    ops=Causal()
    codec=StreamCodec.load(ASSETS/'bytes.json')
    data,addresses=sample()
    dev=data['dev']
    assert addresses==r['addresses']
    model,digest=load(step)
    assert digest==r['results']['float']['sha256']
    decoders={'float':Decoder(model,codec,compact=True)}
    conditions={}
    for name in ARMS[1:]:
        packed=PackedLM.restore(TEMP/f'{step}-{name}.safetensors',r['results'][name]['sha256'],dot)
        record=conditions[name]={}
        for mode,(p,a) in MODES.items():
            if step!=8192 and mode!='combined':
                continue
            decoder=ConsistentDecoder(packed,codec,causal=ops,projection=p,attention=a)
            vals=record[mode]=exact(decoder,dev)
            print(name,mode,dict(vals['total']),dict(vals['first']),round(time.perf_counter()-t0,1))
            if mode=='combined':
                decoders[name]=decoder
    report=dict(bindings=inputs,step=step,cpu=dot.backend,compiler_binary=ops.sha256,
                cases=conditions,run=os.getenv('INVOCATION_ID'))
    if any(cond['combined']['total']['affected'] for cond in conditions.values()):
        report['failure']=True
        write(out,report)
        raise ValueError('Inconsistent combined schedule')
    choices={}
    results={}
    for name,d in decoders.items():
        view,choices[name]=scored(d,dev,choices.get('float'))
        if name=='float':
            for s,z in view['sources'].items():
                assert z['winners']==r['results']['float']['sources'][s]['winners']
        results[name]=view
        view.update(examples=examples(d),delta=paired(view,results['float']))
        print(name,view['total'],round(time.perf_counter()-t0,1))
    times=benchmark(decoders,dev,choices)
    for a in ARMS:
        results[a]['clock']=times[a]
        results[a]['acceleration']=times[a]['rates']['decode']/times['float']['rates']['decode']
        assert times[a]['cache_mismatch']==0
    assert all(sha(k)==v for k,v in inputs.items())
    report.update(results=results,seconds=time.perf_counter()-t0,peak=resource.getrusage(0).ru_maxrss)
    write(out,report)
    print('sealed',sha(out))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int,choices=(8192,32768))
    run(p.parse_args().step)
