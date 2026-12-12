"""Fit a shared evidence-block scorer on the authenticated long inputs."""
import copy
from dataclasses import dataclass
from hashlib import sha256
import math
import os
import resource
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_focus import Locator,STEP,SPAN,describe,extract,lexical,select
from radial.stream_codec import StreamCodec
from research.stream_focus_data import REPORT,PLAN,PUB,corpus,read,sha,write,ASSETS
from research.stream_focus_external import SUPPLEMENT,EXTERNAL


METHOD=PUB/'training-plan.md'
RESULT=PUB/'fit.json'
ASSET=ASSETS/'focus.safetensors'
CONTROL=('overlap','idf')
SEED=24621


def verified():
    docs=(REPORT,EXTERNAL)
    for f in docs:
        assert all(sha(k)==v for k,v in read(f)['inputs'].items())
    subjects=[*docs,PLAN,SUPPLEMENT,METHOD,
              ASSETS/'bytes.json','radial/stream_codec.py','radial/stream_focus.py',
              'research/stream_focus_data.py','research/stream_focus_external.py',
              'research/train_stream_focus.py','tests/test_stream_focus.py']
    return {str(k):sha(k) for k in subjects}


@dataclass
class Point:
    x:torch.Tensor
    y:int
    lang:str
    stream:object=None
    first:int=0
    last:int=0
    fixed:dict=None


def includes(a,b,x):
    return int(x.start<=a and x.stop>=b)


def materialize(codec,part,digest):
    cached={}
    sources=[]
    for n,row in enumerate(corpus(part)):
        # Many English pages occur with several independent questions.
        stream=cached.get(row['page'])
        if stream is None:
            stream=codec.project(row['text'])
            if row['lang']=='en':
                cached[row['page']]=stream
        assert len(stream.ids)==row['n'] and stream.text==row['text']
        features=describe(stream,row['question'])
        a,b=row['start'],row['stop']
        assert row['answer']==stream.text[a:b]
        mid=(a+b-1)//2
        token=next(i for i,(u,v) in enumerate(stream.spans) if u<=mid<v)
        y=token//STEP
        x=torch.from_numpy(features.features)
        assert y<len(x) and torch.isfinite(x).all()
        data=Point(x,y,row['lang'])
        if part!='fit':
            data.first=a
            data.last=b
            data.stream=stream
            data.fixed={mode:includes(a,b,extract(codec,stream,lexical(features,SPAN,mode),SPAN,mode))
                        for mode in CONTROL}
        sources.append(data)
        digest.update(bytes.fromhex(row['id']))
        digest.update(y.to_bytes(4,'little'))
        digest.update(features.features.tobytes())
        if (n+1)%1000==0:
            print(part,n+1,flush=True)
    return sources


def tensors(samples):
    seq=nn.utils.rnn.pad_sequence([v.x for v in samples],batch_first=True)
    y=torch.tensor([v.y for v in samples])
    valid=torch.tensor([len(v.x) for v in samples])[:,None]>torch.arange(seq.shape[1])[None,:]
    return seq,y,valid


def mean(groups):
    return math.fsum(groups.values())/len(groups)


def average(samples,values):
    totals={g:[] for g in ('en','zh')}
    for item,v in zip(samples,values,strict=True):
        totals[item.lang].append(float(v))
    raw={k:math.fsum(v)/len(v) for k,v in totals.items()}
    return dict(by_language=raw,equal=mean(raw))


@torch.inference_mode()
def valid(codec,model,data):
    scores=[]
    goals=[]
    model.eval()
    for i in range(0,len(data),32):
        items=data[i:i+32]
        x,y,valid=tensors(items)
        logits=model(x).masked_fill(~valid,-torch.inf)
        scores.extend(F.cross_entropy(logits,y,reduction='none').tolist())
        for s,v in zip(items,logits,strict=True):
            offset,p=select(v[:len(s.x)].numpy(),len(s.stream.ids),SPAN)
            e=extract(codec,s.stream,offset,SPAN,'learned',p)
            goals.append(includes(s.first,s.last,e))
    return dict(coverage=average(data,goals),nats=average(data,scores))


def train(codec,points,internal):
    torch.manual_seed(SEED)
    net=Locator()
    with torch.no_grad():
        sd,mu=torch.std_mean(torch.cat([s.x for s in points]),dim=0,correction=0)
        net.mean.copy_(mu)
        net.scale.copy_(sd.clamp_min(.0001))
    assert sum(p.numel() for p in net.parameters())<20000
    fixed={k:average(internal,[s.fixed[k] for s in internal]) for k in CONTROL}
    selected=max(CONTROL,key=lambda k:(fixed[k]['equal'],k=='idf'))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    gen=torch.Generator().manual_seed(SEED)
    report=[]
    best=None
    checkpoint=None
    for epoch in range(1,17):
        total=0.
        net.train()
        for ids in torch.randperm(len(points),generator=gen).split(32):
            x,y,valid_mask=tensors([points[i] for i in ids.tolist()])
            optimizer.zero_grad(set_to_none=True)
            logits=net(x).masked_fill(~valid_mask,-torch.inf)
            loss=F.cross_entropy(logits,y)
            total+=float(loss.detach())*len(y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
        summary=valid(codec,net,internal)
        rank=(summary['coverage']['equal'],-summary['nats']['equal'])
        assert all(map(math.isfinite,rank))
        if best is None or rank>best:
            best,chosen,checkpoint=rank,epoch,copy.deepcopy(net.state_dict())
        report.append(dict(epoch=epoch,training_nats=total/len(points),internal=summary))
        print(epoch,round(total/len(points),5),summary['coverage'],selected,chosen,flush=True)
    return checkpoint,dict(epochs=report,fixed=fixed,baseline=selected,chosen=chosen,
                   parameters=sum(p.numel() for p in net.parameters()),
                   buffers=sum(p.numel() for p in net.buffers()))


def main():
    if RESULT.exists() or ASSET.exists():
        raise FileExistsError(RESULT)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    clock=time.monotonic()
    inputs=verified()
    codec=StreamCodec.load(ASSETS/'bytes.json')
    evidence=sha256()
    fit=materialize(codec,'fit',evidence)
    internal=materialize(codec,'internal',evidence)
    t=time.monotonic()
    checkpoint,meta=train(codec,fit,internal)
    finish=time.monotonic()
    assert verified()==inputs
    name=ASSET.with_suffix('.partial')
    save_file(checkpoint,str(name))
    restored=Locator.load(name,sha(name))
    assert valid(codec,restored,internal)==meta['epochs'][meta['chosen']-1]['internal']
    assert read(REPORT)['packed']['fit']==sha(private_file('fit'))
    assert read(REPORT)['packed']['internal']==sha(private_file('internal'))
    name.replace(ASSET)
    write(RESULT,dict(**meta,fit=len(fit),internal=len(internal),seed=SEED,
        model=sha(ASSET),bytes=ASSET.stat().st_size,inputs=inputs,features=evidence.hexdigest(),
        seconds=dict(materialization=t-clock,training=finish-t,total=time.monotonic()-clock),
        peak_kib=resource.getrusage(0).ru_maxrss,run=os.getenv('INVOCATION_ID')))
    print('verified',sha(RESULT))


def private_file(part):
    from research.stream_focus_data import LOCAL
    return LOCAL/(part+'.jsonl.gz')


if __name__=='__main__':
    main()
