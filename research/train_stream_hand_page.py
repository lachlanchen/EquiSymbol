"""Train a small CPU model on blank projection runs, no alphabet lookup."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch
from torch import nn

from radial.stream_hand_page import (GAP_FORMAT,WIDTHS,Splitter,plane)
from research.stream_alphabets import OUT,SOURCES,sha,write
from research.stream_atlas_training import PIN
from research.stream_hand_layout import MODES,pages,learn_examples


FOLDER=Path('models/glyph-stream/handwriting')
WEIGHT=FOLDER/'gaps.npz'
REPORT=OUT/'gaps.json'
FILES=[Path(__file__),OUT/'pages-plan.md',SOURCES,Path('radial/stream_hand_page.py'),
       Path('research/stream_hand_layout.py'),Path('tests/test_stream_hand_page.py')]


def snapshot():
    return {str(k):sha(k) for k in FILES}


def train():
    xs=[]
    ys=[]
    h=hashlib.sha256()
    for mode,example in pages('fit'):
        h.update(bytes.fromhex(example.raster))
        for x,y in learn_examples(example):
            xs.append(x)
            ys.append(y)
    x=torch.from_numpy(np.concatenate(xs))
    y=torch.from_numpy(np.concatenate(ys))[:,None].float()
    mu,sd=x.mean(0),x.std(0).clamp_min(.05)
    z=(x-mu)/sd
    torch.manual_seed(522015)
    blocks=[]
    for a,b in zip(WIDTHS,WIDTHS[1:]):
        blocks.extend([nn.Linear(a,b),nn.SiLU()])
    m=nn.Sequential(*blocks[:-1])
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for epoch in range(60):
        for g in opt.param_groups:
            g['lr']=.0001+.0039*np.cos(np.pi*epoch/120)**2
        for idx in torch.randperm(len(y)).split(384):
            pred=m(z[idx])
            loss=nn.functional.binary_cross_entropy_with_logits(pred,y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        scores=m(z)[:,0]
        loss=nn.functional.binary_cross_entropy_with_logits(scores,y[:,0])
        params=[mu.numpy(),sd.numpy()]
        for layer in m:
            if isinstance(layer,nn.Linear):
                params.extend([layer.weight.T.contiguous().numpy(),layer.bias.numpy()])
        check=(x.numpy()-params[0])/params[1]
        for i in (2,4,6):
            check=check@params[i]+params[i+1]
            if i<6:
                check=check/(1+np.exp(np.clip(-check,-80,80)))
        drift=float(np.max(np.abs(scores.numpy()-check[:,0])))
        if not np.isfinite(drift) or drift>.0001:
            raise ArithmeticError('NumPy implementation differs from training model')
    desc=dict(rasters=h.hexdigest(),pages=1500,gaps=len(y),cuts=int(y.sum()),
         final_bce=float(loss),agreement=float(((scores>=0)==y[:,0].bool()).float().mean()),
         trainables=sum(k.numel() for k in m.parameters()),precision_drift=drift)
    return tuple(params),desc


def assess(splitter,dev):
    stats={key:dict(original=0,hit=0,with_line=0,extra=0,exact_pages=0,pages=0)
           for key in MODES}
    for mode,page,mask in dev:
        a=stats[mode]
        boxes=splitter.locate(mask)
        matches=sum(i!=-1 for i in page.align(boxes))
        a['original']+=len(page.ink)
        a['hit']+=matches
        a['with_line']+=sum(i!=-1 for i in page.align(boxes,True))
        a['extra']+=len(boxes)-matches
        a['exact_pages']+=int(tuple(boxes)==page.ink)
        a['pages']+=1
    def add(s):
        return sum(t[s] for t in stats.values())
    return dict(cut=splitter.threshold,hit=add('hit'),extra=add('extra'),
           accuracy=add('hit')/add('original'),results=stats)


def choose(choices):
    return max(choices,key=lambda k:(k['accuracy'],-k['extra'],k['cut']))


def main():
    start=time.monotonic()
    if sha(SOURCES)!=PIN or WEIGHT.exists() or REPORT.exists():
        raise ValueError('Source binding or existing training result')
    pins=snapshot()
    params,learn=train()
    print('trained',learn)
    dev=[(k,page,plane(page.photo)[1]) for k,page in pages('dev')]
    raw=hashlib.sha256(b''.join(bytes.fromhex(p.raster) for _,p,_ in dev)).hexdigest()
    simple=[assess(Splitter(j/100),dev) for j in range(5,51,3)]
    calibrated=[assess(Splitter(j/4,params),dev) for j in range(-10,11,2)]
    control=choose(simple)
    chosen=choose(calibrated)
    use_model=chosen['hit']>=control['hit']+20
    decision=chosen if use_model else control
    assert snapshot()==pins
    FOLDER.mkdir(parents=True,exist_ok=True)
    np.savez(WEIGHT,schema=GAP_FORMAT,cut=decision['cut'],learned=use_model,
             **({f'p{i}':p for i,p in enumerate(params)} if use_model else {}))
    deploy=Splitter.load(WEIGHT,expected=sha(WEIGHT))
    t=time.monotonic()
    assert assess(deploy,dev)==decision
    replay=time.monotonic()-t
    write(REPORT,dict(data=PIN,pins=pins,learning=learn,
          development=raw,baselines=simple,networks=calibrated,control=control,
          learned=chosen,deploy=decision,learned_selected=use_model,
          file=sha(WEIGHT),bytes=WEIGHT.stat().st_size,replay_seconds=replay,
          seconds=time.monotonic()-start,invocation=os.environ.get('INVOCATION_ID'),
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('baseline',control)
    print('network',chosen)
    print('sealed',sha(WEIGHT),sha(REPORT))


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main()
