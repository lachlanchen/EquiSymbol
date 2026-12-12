"""Train two visually addressed readers. The resulting choice precedes evaluation."""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from radial.stream_atlas import Reader,StrokeEncoder,features,FORMAT,STYLES
from research.stream_alphabets import (PROTOCOL,OUT,ATLAS,TRAIN,path,SOURCES,
                                      sha,write,read,registered)
from research.stream_atlas_training import (
    PIN,UPDATES,SEED,VIEWS,load,schedule,episodes,frames,augment,loss,
    learning_rate,validate,choose,name,hash_array)


PLAN=OUT/'training-plan.md'
HERE=Path(__file__)
ADMIT=OUT/'preflight.json'
RESULT=OUT/'fit.json'
TARGET=ATLAS/'reader'
FIXED=(HERE,PLAN,PROTOCOL,SOURCES,Path('tests/test_stream_atlas.py'),
       Path('tests/test_stream_atlas_training.py'),Path('research/stream_atlas_training.py'),
       Path('research/stream_alphabets.py'),*(Path('radial')/f'stream_{z}.py'
       for z in ('atlas','folio','capture','field','actions','codec','symbols')))
LIMIT=14.6*2**30


def pins():
    registered(PIN,TRAIN)
    return {str(k):sha(k) for k in FIXED}


def prepare():
    train,counts=load('fit')
    other,groups=load('dev')
    paired,angles=schedule(counts)
    trials=list(episodes(groups))
    table=[(i,t,k.tolist(),q.tolist(),y.tolist()) for i,t,k,q,y in trials]
    boundary=dict(sizes=counts,development=groups,
          training_px=hash_array(train),other_px=hash_array(other),
          schedule=hash_array(paired),rotations=hash_array(angles),
          decisions=sum(len(r[-1]) for r in trials),
          episodes=hashlib.sha256(json.dumps(table).encode()).hexdigest())
    return boundary,train,other,paired,angles,trials


def record(net):
    n=sum(p.numel() for p in net.parameters())
    if n>=1_600_000:
        raise ValueError('Invalid width')
    return n


def preflight():
    begin=time.monotonic()
    if ADMIT.exists():
        raise FileExistsError(ADMIT)
    if torch.cuda.is_available() or torch.get_num_threads()!=1:
        raise ValueError('CPU only')
    fixed=pins()
    gate,data,dev,pairs,angles,events=prepare()
    # A forward and gradient at actual geometry. Discard before fitting.
    test={}
    for index,style in enumerate(STYLES):
        torch.manual_seed(SEED+index)
        model=StrokeEncoder(style).train().to(memory_format=torch.channels_last)
        src=data[pairs[0]]
        x=augment(src,torch.from_numpy(angles[0]),frames('cpu'),
                  torch.Generator().manual_seed(SEED))
        h=model(x)
        obj,accuracy=loss(h)
        obj.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert torch.isfinite(obj)
        learning=record(model)
        del h
        descriptor=features(model.eval(),src[:5],4)
        assert torch.allclose(descriptor.norm(dim=-1),torch.ones(5),rtol=1e-5)
        test[style]=dict(n=learning,objective=float(obj.detach()),training_accuracy=float(accuracy))
        print(style,test[style])
        del model,descriptor,obj
    assert pins()==fixed
    write(ADMIT,dict(pins=fixed,gate=gate,tests=test,seconds=time.monotonic()-begin,
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          invocation=os.environ.get('INVOCATION_ID')))
    print('admitted',sha(ADMIT),gate['decisions'])


def do_fit(style,train,indices,angle,dev,trials):
    start=time.monotonic()
    torch.manual_seed(SEED+list(STYLES).index(style))
    rng=torch.Generator(device='cuda').manual_seed(SEED)
    net=StrokeEncoder(style).to(device='cuda',memory_format=torch.channels_last).train()
    running=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015,betas=(.9,.995),fused=True)
    a=[v for v in running.state_dict().values() if v.is_floating_point()]
    b=[v for v in net.state_dict().values() if v.is_floating_point()]
    base=frames('cuda')
    rows=[]
    total=torch.zeros(3,device='cuda')
    clock=time.monotonic()
    last=0
    for j in range(1,UPDATES+1):
        opt.param_groups[0]['lr']=learning_rate(j)
        x=augment(train[indices[j-1]],angle[j-1],base,rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            h=net(x)
        obj,acc=loss(h)
        obj.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(a,b,max(.012,2./(j+1)))
            total+=torch.stack((obj.detach(),acc,norm))
        if j in (1,16,64) or j%256==0:
            avg=total/(j-last)
            if not avg.isfinite().all():
                raise ArithmeticError('Nonfinite training interval')
            v=[float(z) for z in avg.tolist()]
            rs=dict(step=j,lr=learning_rate(j),loss=v[0],accuracy=v[1],norm=v[2],
                    seconds=time.monotonic()-clock,peak=torch.cuda.max_memory_allocated())
            if rs['peak']>LIMIT:
                raise MemoryError('Optical training over budget')
            print(style,j,round(v[0],5),round(v[1],4),round(rs['seconds'],2),
                  round(rs['peak']/2**20,1),flush=True)
            rows.append(rs)
            total.zero_()
            last=j
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    del net,opt,a,b,h,obj,x
    file=TARGET/(style+'.safetensors')
    state={k:v.detach().cpu().contiguous() for k,v in running.state_dict().items()}
    save_file(state,str(file))
    params=record(running)
    res=dict(style=style,file=file.name,parameters=params,weights=sha(file),bytes=file.stat().st_size,
            seed=SEED+list(STYLES).index(style),steps=UPDATES,seconds=seconds,measurements=rows)
    results={}
    for views in VIEWS:
        desc=features(running,dev,views)
        summary=validate(desc,trials)
        results[name(style,views)]=dict(style=style,views=views,**summary)
        print('development',style,views,summary['accuracy'],summary['threshold'],
              summary['balanced'],flush=True)
    res['total_seconds']=time.monotonic()-start
    return res,results


def fit(admission):
    if sha(ADMIT)!=admission or read(ADMIT)['pins']!=pins():
        raise ValueError('Unverified preflight')
    if RESULT.exists() or TARGET.exists():
        raise FileExistsError(TARGET)
    if torch.cuda.device_count()!=1 or torch.cuda.mem_get_info()[0]<LIMIT:
        raise RuntimeError('Need an admitted GPU')
    if '4090' not in torch.cuda.get_device_name():
        raise ValueError('Wrong GPU')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    start=time.monotonic()
    boundary,x,y,ix,a,events=prepare()
    if read(ADMIT)['gate']!=json.loads(json.dumps(boundary)):
        raise ValueError('Changed examples')
    TARGET.mkdir(exist_ok=False)
    d=x.cuda()
    dev=y.cuda()
    order=torch.from_numpy(ix).cuda()
    turns=torch.from_numpy(a).cuda()
    fit_record={}
    development={}
    for key in STYLES:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        record,stats=do_fit(key,d,order,turns,dev,events)
        fit_record[key]=record
        development.update(stats)
    winner=choose(development)
    cfg=development[winner]
    report=fit_record[cfg['style']]
    layer=TARGET/'model.json'
    write(layer,dict(format=FORMAT,style=cfg['style'],parameters=report['parameters'],
          file=report['file'],weights=report['weights'],threshold=cfg['threshold'],views=cfg['views']))
    reader=Reader.load(layer,expected=sha(layer))
    assert reader.model.style==cfg['style']
    # The final decision is written before any challenge image is opened.
    assert read(ADMIT)['pins']==pins()
    write(RESULT,dict(admission=admission,software=torch.__version__,device=torch.cuda.get_device_name(),
           fits=fit_record,development=development,selected=winner,manifest=sha(layer),
           samples=int(ix.size),invocation=os.environ.get('INVOCATION_ID'),
           seconds=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('sealed',winner,sha(layer),sha(RESULT))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['preflight','fit'])
    parser.add_argument('pin',nargs='?')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    if args.stage=='preflight':
        preflight()
    else:
        fit(args.pin)
