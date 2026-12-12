"""Matched width and residual correction at fixed corpus steps."""
import argparse
import gc
import hashlib
import os
from pathlib import Path
import resource
import time

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from radial.stream_language import StreamLM
from radial.stream_slim import CausalMoments,array_hash,narrow
from research.stream_legend import EVIDENCE,read,write,sha
from research.stream_mixture import BASE,PUBLIC,SOURCES,raw,Collection
from research.pilot_stream import architecture

PLAN=EVIDENCE/'thinning-plan.md'
OUT=EVIDENCE/'width'
WIDTHS=(1664,1600,1472,1344)
METHODS=('delete','ridge')
SEED=771040


def bindings():
    fixed=read(PUBLIC/'initial.json')['pins']
    assert all(sha(k)==v for k,v in fixed.items())
    assert sha(BASE/'excluded.json')==read(PUBLIC/'mixture.json')['files']['excluded.json']
    files=(PLAN,PUBLIC/'initial.json',PUBLIC/'mixture.json','radial/stream_slim.py',
           'research/check_stream_slim.py','tests/test_stream_slim.py')
    return {str(k):sha(k) for k in files}


def load(step):
    log=PUBLIC/'result.json'
    entry=next(x for x in read(log if log.exists() else BASE/'progress.json')['evaluations'] if x['step']==step)
    ckpt=BASE/'checkpoints'/f'language-{step:06}.safetensors'
    assert sha(ckpt)==entry['weights']
    model=StreamLM(architecture())
    model.load_state_dict(load_file(str(ckpt)),strict=True)
    return model.eval().requires_grad_(False),entry['weights']


def sample():
    index=read(PUBLIC/'mixture.json')['statistics']
    excluded=read(BASE/'excluded.json')
    addresses={}
    data={}
    for part in ('fit','dev'):
        addresses[part]={}
        data[part]={}
        for j,name in enumerate(SOURCES):
            stream=Collection(raw(name,part),excluded[name] if part=='fit' else [])
            if part=='fit':
                assert stream.n==index[name]['unique_tokens']
            rng=np.random.default_rng(SEED+2*j+int(part=='dev'))
            offsets=rng.choice(stream.n//513,4,replace=False)*513
            buf=np.empty((4,513),dtype='<i2')
            for p,row in zip(offsets,buf,strict=True):
                stream.copy(int(p),row)
            addresses[part][name]=dict(starts=offsets.tolist(),sha256=hashlib.sha256(buf.tobytes()).hexdigest())
            data[part][name]=torch.from_numpy(buf).long()
    return data,addresses


def measure(model,groups,reference=None):
    report={}
    trace={}
    out=[]
    elapsed=0.
    for name,s in groups.items():
        chunks=[]
        for batch in s.split(2):
            tic=time.perf_counter()
            z=model(batch[:,:-1])
            elapsed+=time.perf_counter()-tic
            y=batch[:,1:].contiguous()
            uncommon=(model.dic.unpack[y]>=model.dic.main.shape[0])
            nll=F.cross_entropy(z.transpose(1,2).contiguous(),y,reduction='none')
            assert nll.isfinite().all()
            chunks.append(torch.stack((nll.double(),z.argmax(-1).double(),y.double(),uncommon.double()),-1))
            del z
        vals=torch.cat(chunks).reshape(-1,4)
        trace[name]=vals[:,1].long().clone()
        other=trace[name] if reference is None else reference[name]
        def metric(v,base):
            assert len(v)>0
            return dict(targets=len(v),loss=float(v[:,0].mean()),correct=int((v[:,1]==v[:,2]).sum()),
                        unchanged=int((base==v[:,1]).sum()))
        mask=vals[:,3]==1
        report[name]=dict(total=metric(vals,other),tail=metric(vals[mask],other[mask]),
                          predictions=array_hash(trace[name]))
        out.append(vals)
    agg=torch.cat(out)
    ref=torch.cat(list((trace if reference is None else reference).values()))
    mask=agg[:,3]==1
    return dict(sources=report,total=metric(agg,ref),tail=metric(agg[mask],ref[mask]),seconds=elapsed,
                throughput=len(agg)/elapsed,parameters=sum(x.numel() for x in model.parameters())),trace


def paired(view,control):
    rng=np.random.default_rng(SEED+2)
    starts=rng.integers(len(SOURCES),size=(10000,len(SOURCES)))
    pairs={}
    for part in ('total','tail'):
        delta=np.array([view['sources'][name][part]['loss']-control['sources'][name][part]['loss'] for name in SOURCES])
        pairs[part]=dict(mean=float(delta.mean()),worst=float(delta.max()),
                      interval=np.quantile(delta[starts].mean(1),[.025,.975]).tolist(),
                      improved=int((delta<0).sum()))
    return pairs


def verdict(a,b):
    assert a['addresses']==b['addresses'] and a['inputs']==b['inputs']
    scores=[]
    for arm in a['results']:
        if arm=='full':
            continue
        x,y=a['results'][arm],b['results'][arm]
        assert x['parameters']==y['parameters']
        vals=[u['delta']['total'] for u in (x,y)]
        view=dict(arm=arm,parameters=x['parameters'],worst_mean=max(v['mean'] for v in vals),
                  worst_source=max(v['worst'] for v in vals))
        view['qualifies']=view['worst_mean']<=.03 and view['worst_source']<=.10
        scores.append(view)
    passing=sorted((v for v in scores if v['qualifies']),key=lambda v:(
                v['parameters'],v['worst_mean'],not v['arm'].startswith('delete')))
    return dict(checks=scores,selected=passing[0]['arm'] if passing else 'full')


@torch.inference_mode()
def main(step):
    dest=OUT/f'{step}.json'
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    begin=time.monotonic()
    torch.manual_seed(SEED)
    frozen=bindings()
    net,digest=load(step)
    data,addresses=sample()
    x=next(iter(data['fit'].values()))[:1,:256]
    with CausalMoments(net) as m:
        for i,(name,t) in enumerate(data['fit'].items()):
            net.states(t[:,:-1])
            if i%3==0:
                print('calibration',name,round(time.monotonic()-begin,1),flush=True)
    assert set(m.observed)=={len(SOURCES)*4*512}
    stage=time.monotonic()
    identity,_=narrow(net,m.gram,net.cfg.hidden,'ridge')
    assert all(torch.equal(a,b) for a,b in zip(identity.state_dict().values(),net.state_dict().values(),strict=True))
    assert torch.equal(identity(x),net(x))
    del identity
    gc.collect()
    base,ref=measure(net,data['dev'])
    results={'full':base}
    print('base',base['parameters'],base['total']['loss'],round(base['throughput']),flush=True)
    for width in WIDTHS:
        for rule in METHODS:
            label=f'{rule}-{width}'
            start=time.monotonic()
            alt,details=narrow(net,m.gram,width,rule)
            duration=time.monotonic()-start
            alt(x)
            card,_=measure(alt,data['dev'],ref)
            del alt
            gc.collect()
            expected=3*net.cfg.width*(net.cfg.hidden-width)*net.cfg.depth
            assert base['parameters']-card['parameters']==expected
            card.update(removed=expected,layers=details,delta=paired(card,base),build_seconds=duration)
            if rule=='ridge':
                prior=results[f'delete-{width}']
                assert [row['retained'] for row in details]==[row['retained'] for row in prior['layers']]
                card['vs_deletion']=paired(card,prior)
            results[label]=card
            print(label,card['parameters'],card['delta']['total'],round(card['throughput']),
                      round(time.monotonic()-begin,2),flush=True)
    assert bindings()==frozen
    record=dict(inputs=frozen,weights=digest,step=step,addresses=addresses,results=results,
                full_width_identity=True,calibration=m.observed[0],calibration_seconds=stage-begin,
                run=os.getenv('INVOCATION_ID'),seconds=time.monotonic()-begin,peak_kib=resource.getrusage(0).ru_maxrss)
    write(dest,record)
    if step==32768:
        other=OUT/'8192.json'
        checks=verdict(read(other),read(dest))
        write(OUT/'decision.json',dict(inputs={str(f):sha(f) for f in (other,dest)},**checks))
        print('selected',checks['selected'])
    print('sealed',sha(dest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int,choices=(8192,32768))
    main(p.parse_args().step)
