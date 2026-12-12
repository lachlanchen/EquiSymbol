"""Local optimizer geometry. Uses exported CPU states, never the running model."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from radial.stream_language import StreamLM
from research.pilot_stream import architecture
from research.stream_legend import EVIDENCE,sha,read,write
from research.stream_mixture import BASE,PUBLIC,SOURCES,raw,Collection
from research.stream_shape import FOLDER as SHAPE,PUB as SHAPE_PUB


PLAN=EVIDENCE/'shape-transfer-plan.md'
HERE=EVIDENCE/'theory'
SCALE=.25
DISTANCE=.001
KINDS=('plain','shape','permuted')
RULES=('gradient','adam')


def norm2(x):
    return sum(float(a.flatten().dot(a.flatten())) for a in x)


def dot(x,y):
    return sum(float(a.flatten().dot(b.flatten())) for a,b in zip(x,y,strict=True))


def apply(g,rule):
    if rule=='gradient':
        return g
    if rule=='adam':
        return g/(g.abs()+1.e-8)
    raise ValueError(rule)


def change(g,rule,a):
    """One unit of simultaneous motion on a free table and the extra shape map."""
    delta=apply(g,rule)
    if a is not None:
        delta=delta+SCALE*(a@apply(SCALE*(a.T@g),rule))
    return delta


def control():
    dtype=torch.float64
    b=torch.tensor([[1.,2.],[3.,-2.],[0.,1.]],dtype=dtype,requires_grad=True)
    phi=torch.tensor([[1.,0.],[0.,1.],[.8,.6]],dtype=dtype)
    w=torch.tensor([[1.,2.],[.5,-1.]],dtype=dtype,requires_grad=True)
    table=b+SCALE*(phi@w)
    loss=(table[0].sin()+table[1].cos()).sum()
    g,direct,indirect=torch.autograd.grad(loss,(table,b,w))
    assert torch.equal(direct,g) and bool((g[2]==0.).all())
    result={}
    for rule in RULES:
        moved=(b-apply(direct,rule))+SCALE*(phi@(w-apply(indirect,rule)))
        actual=(table-moved).detach()
        error=float((actual-change(g,rule,phi)).abs().max())
        assert error<1.e-14 and actual[2].norm()>0
        result[rule]=dict(max_difference=error,third_direct=float(g[2].norm()),
                          third_shift=actual[2].tolist())
    return result


def sample(group,j,exclude,fit):
    source=Collection(raw(group,'fit' if fit else 'dev'),exclude if fit else [])
    start=257*np.random.default_rng(615900+2*j+(0 if fit else 1)).choice(
        source.n//257,size=4,replace=False)
    buf=np.empty((4,257),dtype='<i2')
    for offset,row in zip(start,buf,strict=True):
        source.copy(int(offset),row)
    return (torch.from_numpy(buf).long(),dict(length=source.n,positions=start.tolist(),
             source=hashlib.sha256(buf.tobytes()).hexdigest()))


def nll(model,seq):
    logits=model(seq[:,:-1])
    return F.cross_entropy(logits.flatten(0,1),seq[:,1:].flatten())


def derivative(model,params,seq):
    # Use one example per graph so that the peak excludes the three other paths.
    grad=tuple(torch.zeros_like(p) for p in params)
    value=0.
    for row in seq.split(1):
        loss=nll(model,row)/len(seq)
        value+=float(loss.detach())
        for buf,u in zip(grad,torch.autograd.grad(loss,params),strict=True):
            buf.add_(u)
    return value,grad


@torch.no_grad()
def check(model,seq,params,base,table,g,h,old_loss,rule):
    direction=tuple(change(g0,rule,s) for g0,s in zip(g,table,strict=True))
    size=math.sqrt(norm2(direction))
    scale=DISTANCE/size
    training=dot(direction,g)
    predicted=dot(direction,h)
    if rule=='gradient':
        assert training>=norm2(g)*(1.-1.e-12)
    try:
        for param,original,step in zip(params,base,direction,strict=True):
            param.copy_(original).add_(step,alpha=-scale)
        measured=math.sqrt(norm2([p-a for p,a in zip(params,base,strict=True)]))
        assert abs(measured-DISTANCE)<1.e-13
        actual=old_loss-math.fsum(float(nll(model,row)) for row in seq.split(1))/len(seq)
    finally:
        for param,original in zip(params,base,strict=True):
            param.copy_(original)
    return dict(raw_norm=size,distance=measured,train_dot=training,
                predicted=scale*predicted,cosine=predicted/(size*math.sqrt(norm2(h))),
                actual=actual,nonlinear=actual-scale*predicted)


def trial(model,features,g,j,excluded):
    start=time.monotonic()
    params=(model.dic.main,model.dic.small)
    original=[p.detach().clone() for p in params]
    train,ta=sample(g,j,excluded,True)
    dev,da=sample(g,j,excluded,False)
    first,u=derivative(model,params,train)
    before,v=derivative(model,params,dev)
    results={r:{mode:check(model,dev,params,original,features[mode],u,v,before,r)
                      for mode in KINDS} for r in RULES}
    assert all(torch.equal(p,x) for x,p in zip(original,params,strict=True))
    return dict(train=ta,dev=da,train_nats=first,dev_nats=before,
                train_norm=math.sqrt(norm2(u)),dev_norm=math.sqrt(norm2(v)),
                results=results,seconds=time.monotonic()-start)


def summarize(rows):
    report={}
    indices=np.random.default_rng(615920).integers(len(rows),size=(10000,len(rows)))
    for rule in RULES:
        table=report[rule]={}
        for key in ('cosine','predicted','actual'):
            values={k:np.asarray([t['results'][rule][k][key] for t in rows.values()]) for k in KINDS}
            pairs={}
            for c in ('plain','permuted'):
                x=values['shape']-values[c]
                pairs[c]=dict(gain=float(x.mean()),positive=int((x>0.).sum()),
                    interval=np.quantile(x[indices].mean(axis=1),[.025,.975]).tolist())
            table[key]=dict(means={k:float(v.mean()) for k,v in values.items()},shape_minus=pairs)
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('step',type=int,choices=(8192,32768))
    step=ap.parse_args().step
    out=HERE/f'transfer-{step}.json'
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    wall=time.monotonic()
    cpu=time.process_time()
    controls=control()
    initial=read(PUBLIC/'initial.json')
    for key,value in initial['pins'].items():
        assert sha(key)==value,key
    log=(BASE/'progress.json') if not (PUBLIC/'result.json').exists() else PUBLIC/'result.json'
    candidate=next(t for t in read(log)['evaluations'] if t['step']==step)
    checkpoint=BASE/'checkpoints'/f'language-{step:06d}.safetensors'
    assert sha(checkpoint)==candidate['weights']
    art=read(SHAPE_PUB/'assets.json')
    assert sha(SHAPE/'atlas.npz')==art['weights']
    info=read(PUBLIC/'mixture.json')
    assert sha(BASE/'excluded.json')==info['files']['excluded.json']
    excluded=read(BASE/'excluded.json')
    net=StreamLM(architecture())
    net.load_state_dict(load_file(str(checkpoint)))
    net.eval().requires_grad_(False).double()
    net.dic.main.requires_grad_(True)
    net.dic.small.requires_grad_(True)
    order=net.dic.unpack.argsort()
    data=np.load(SHAPE/'atlas.npz')
    images=torch.from_numpy(data['shape']).double()
    false=images[torch.from_numpy(data['control']).long()]
    features=dict(plain=(None,None),shape=images[order].split([4096,12288]),
                  permuted=false[order].split([4096,12288]))
    rows={}
    for j,g in enumerate(SOURCES):
        result=trial(net,features,g,j,excluded[g])
        assert result['train']['length']==info['statistics'][g]['unique_tokens']
        rows[g]=result
        print(j,g,'time',round(result['seconds'],1),'RSS KiB',resource.getrusage(0).ru_maxrss,flush=True)
    report=summarize(rows)
    paths=[PLAN,Path(__file__).resolve().relative_to(Path.cwd()),PUBLIC/'initial.json',
           PUBLIC/'mixture.json',SHAPE_PUB/'assets.json']
    write(out,dict(step=step,checkpoint=candidate['weights'],distance=DISTANCE,
        precision='float64, folded FP32 state',fixture=controls,sources=rows,
        summary=report,inputs={str(k):sha(k) for k in paths},
        seconds=time.monotonic()-wall,cpu=time.process_time()-cpu,
        peak_kib=resource.getrusage(0).ru_maxrss,run=os.getenv('INVOCATION_ID')))
    print(report['gradient']['cosine'],report['adam']['cosine'])


if __name__=='__main__':
    main()
