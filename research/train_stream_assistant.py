"""One or two cards, fixed source order, full supervision of every assistant turn."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

from radial.ink_model import restore_language
from radial.stream_pointer import AddressHead
from research.stream_legend import EVIDENCE,ROOT,read,sha,write
from research.stream_runtime import job,atomic_state
from research.stream_assistant_order import SCHEDULE,PACK,ACC,PUBLIC
from research.stream_packs import StreamPacks,Validation
from research.stream_objective import AssistantFit,costs
from research.train_stream_corpus import (energy,measure as measure_text,validation as text_sample,
        state_path as corpus_file,STEPS as CORPUS_STEPS,PUBLIC as CORPUS)

SAVE=ROOT/'assistant'
ARM=('shared','ordinary','address')
SEED=222011
INTERVAL=2048
PREFLIGHT=PUBLIC/'devices.json'
FILES=('radial/stream_language.py','radial/stream_codec.py','radial/stream_pointer.py',
       'radial/stream_dialogue.py','radial/ink_model.py',
       *('research/'+s+'.py' for s in ('stream_runtime','stream_packs','stream_assistant_order',
         'stream_episodes','stream_kernels','stream_address_kernels','stream_objective',
         'train_stream_corpus','train_stream_assistant','preflight_stream_assistant')))
PACK_SHA='089d2f4c3a29ffb2ef1cf498a8c6af576582a54453ed6720cd2ff22f31171b38'
ORDER_SHA='4f741dfa2303e98e1965f63cbe79e97b8463288c673f8d60582d7a374e4015a7'


def method_pins():
    paths=[*FILES,SCHEDULE,PUBLIC/'packs.json',PUBLIC/'gradient.json',CORPUS/'result.json',
           *(EVIDENCE/(s+'-plan.md') for s in ('adaptation','address','packed'))]
    pins={str(k):sha(k) for k in paths}
    if pins[str(SCHEDULE)]!=ORDER_SHA or pins[str(PUBLIC/'packs.json')]!=PACK_SHA:
        raise ValueError('Unrecognized sampling plan')
    for cert in (PUBLIC/'packs.json',PUBLIC/'gradient.json'):
        for k,v in read(cert)['inputs'].items():
            if pins.get(k,sha(k))!=v:
                raise ValueError('Invalid CPU check for '+k)
    return pins


def receipt(arm):
    if arm not in ARM:
        raise ValueError(arm)
    return PUBLIC/(arm+'.json')


def exported(arm,i):
    return SAVE/arm/f'assistant-{i:06d}.safetensors'


def parent(arm):
    path=CORPUS/'result.json' if arm=='shared' else receipt('shared')
    evidence=read(path)
    selected=evidence['selected']
    step=selected['step']
    if arm=='shared':
        weights=corpus_file(step)
        if evidence['step']!=CORPUS_STEPS or evidence['mixture']!=sha(CORPUS/'mixture.json'):
            raise ValueError('Incomplete corpus stage')
    else:
        weights=exported('shared',step)
        if evidence['step']!=read(SCHEDULE)['stages']['shared']['steps']:
            raise ValueError('Incomplete shared stage')
    if weights.name!=selected['file'] or sha(weights)!=selected['weights']:
        raise ValueError('Incorrect parent checkpoint')
    return dict(config=evidence['config'],file=str(weights),weights=selected['weights'],
                origin=str(path),receipt=sha(path),step=step)


def initialize(origin,use_addresses,device):
    model,old=restore_language(Path(origin['file']),origin['config'],origin['weights'],device)
    if old is not None:
        raise ValueError('Parent already has an address layer')
    torch.manual_seed(SEED)
    addr=AddressHead(model.cfg.width,64).to(device) if use_addresses else None
    return AssistantFit(model,addr).train()


def learning_rate(step,total,shared):
    if not 1<=step<=total:
        raise ValueError('Undefined learning rate')
    high,low=(.00015,.000045) if shared else (.000065,.000008)
    ramp=max(1,round(.02*total))
    if step<=ramp:
        return high*step/ramp
    return low+(high-low)*(.5+.5*math.cos(math.pi*(step-ramp)/(total-ramp)))


def optimizer(module):
    groups={}
    for name,p in module.named_parameters():
        key=(3 if name.startswith('address.') else 1,.05 if p.ndim>=2 else 0.)
        groups.setdefault(key,[]).append(p)
    return torch.optim.AdamW([dict(params=params,scale=scale,weight_decay=wd)
                for (scale,wd),params in groups.items()],lr=.00015,betas=(.9,.95),
                fused=next(module.parameters()).is_cuda)


def backwards(net,batches,index,rank,world,device):
    """Process one global update. Caller must zero gradients first."""
    totals=torch.zeros(3,device=device,dtype=torch.float32)
    items=batches.selection(index,rank,world)
    divisor=batches.divisor(index,world)
    for j,i in enumerate(items):
        data=batches.get(i,device)
        with (net.no_sync() if world>1 and j+1<len(items) else nullcontext()):
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.device(device).type=='cuda'):
                loss,raw=net(data,divisor)
            loss.backward()
        totals[0]+=loss.detach()
        totals[1:]+=raw
    return totals


def update(owner,module,ddp,opt,data,step,lr):
    for g in opt.param_groups:
        g['lr']=g['scale']*lr
    opt.zero_grad(set_to_none=True)
    stats=backwards(ddp,data,step-1,owner.rank,owner.world,owner.device)
    grad=torch.nn.utils.clip_grad_norm_(module.parameters(),1.)
    opt.step()
    return torch.cat((stats,grad.view(1)))


@torch.no_grad()
def assess(owner,module,dev):
    """Partition complete development packs across ranks and sum, never average averages."""
    module.eval()
    names=sorted(dev.groups)
    totals=torch.zeros((len(names),3),device=owner.device,dtype=torch.float64)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i,name in enumerate(names):
            for j,p in enumerate(dev.batches(name,owner.device)):
                if j%owner.world!=owner.rank:
                    continue
                x,y=costs(module.language,module.address,p)
                totals[i,0]+=x.sum(dtype=torch.float64)
                totals[i,1]+=y.sum(dtype=torch.float64)
                totals[i,2]+=(p.targets>=0).sum()
    rows=owner.sum(totals).tolist()
    module.train()
    score={}
    for name,(mixture,plain,n) in zip(names,rows):
        if n!=dev.expected[name] or not n or not math.isfinite(mixture+plain):
            raise ValueError('Incorrect validation '+name)
        score[name]=dict(n=int(n),nats=mixture/n,disabled=plain/n)
    if len(score)!=11:
        raise ValueError('Missing source')
    return dict(nats=math.fsum(v['nats'] for v in score.values())/len(score),
                disabled=math.fsum(v['disabled'] for v in score.values())/len(score),
                groups=score)


def select_shared(best,final):
    return final if final['nats']<=best['nats']+.02 else best


def export(module,arm,step):
    path=exported(arm,step)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.part')
    weights=module.language.state_dict()
    if module.address is not None:
        weights.update({'address.'+k:v for k,v in module.address.state_dict().items()})
    save_file(weights,str(temp))
    os.replace(temp,path)
    return dict(file=path.name,weights=sha(path),bytes=path.stat().st_size)


def resume(checkpoint,module,opt,pins,origin):
    if not checkpoint.exists():
        return dict(step=0,pins=pins,origin=origin,best=None,sessions=[],curve=[],validation=[],seconds=0.)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['pins']!=pins or saved['origin']!=origin or saved['validation'][-1]['step']!=saved['step']:
        raise ValueError('Mismatched restart evidence')
    module.load_state_dict(saved.pop('model'))
    opt.load_state_dict(saved.pop('optimizer'))
    return saved


def verify_preflight(pins):
    record=read(PREFLIGHT)
    if not record['passed'] or record['inputs']!=pins:
        raise ValueError('Device preflight missing or stale')
    return {**pins,str(PREFLIGHT):sha(PREFLIGHT)}


def train(owner,arm):
    started=time.monotonic()
    stamp=time.time()
    meter=energy(owner.gpus) if owner.master else None
    dest=receipt(arm)
    if dest.exists():
        raise FileExistsError(dest)
    pins=verify_preflight(method_pins())
    if arm!='shared':
        rules=EVIDENCE/'assistant-selection.md'
        pins[str(rules)]=sha(rules)
    origin=parent(arm)
    if any(item!=(pins,origin) for item in owner.objects((pins,origin))):
        raise ValueError('Workers see different training inputs')
    shared=arm=='shared'
    stage='shared' if shared else 'matched'
    data=StreamPacks(stage,check=owner.master)
    dev=Validation()
    if dev.expected!=read(PUBLIC/'packs.json')['dev']:
        raise ValueError('Development sample has changed')
    base,index=text_sample()
    if index!=read(CORPUS/'result.json')['validation']:
        raise ValueError('Text sample has changed')
    owner.barrier()
    module=initialize(origin,arm=='address',owner.device)
    opt=optimizer(module)
    root=SAVE/arm
    root.mkdir(parents=True,exist_ok=True)
    restart=root/'resume.pt'
    state=resume(restart,module,opt,pins,origin)
    first=state['step']
    notes=dict(start_step=first,start=meter,utc=stamp,world=owner.world,torch=str(torch.__version__),
               cuda=str(torch.version.cuda),invocation=os.environ.get('INVOCATION_ID'))
    state['sessions'].append(notes)
    parts=module.language.parameters_by_part()
    parts['address']=sum(p.numel() for name,p in module.named_parameters() if name.startswith('address.'))
    parts['total']+=parts['address']
    ddp=owner.distribute(module,bucket_cap_mb=32,broadcast_buffers=False)
    if owner.master:
        if state['best'] and shared:
            assert sha(exported(arm,state['best']['step']))==state['best']['weights']
        write(PUBLIC/f'{arm}-start-{first}.json',dict(arm=arm,inputs=pins,origin=origin,session=notes,
              seed=SEED,parameters=parts,steps=data.steps))
        print('training',arm,first,data.steps,'params',parts,'setup',time.monotonic()-started,flush=True)
    torch.cuda.reset_peak_memory_stats()
    owner.barrier()
    torch.cuda.synchronize()
    interval=torch.zeros(4,device=owner.device)
    previous=first
    past=state['seconds']
    t_start=last=time.monotonic()
    for i in range(first+1,data.steps+1):
        lr=learning_rate(i,data.steps,shared)
        interval+=update(owner,module,ddp,opt,data,i,lr)
        evaluate=i%INTERVAL==0 or i==data.steps
        if i%64==0 or i-first in (4,16) or evaluate:
            loss,mix,ordinary,norm=owner.sum(interval).tolist()
            if not math.isfinite(loss+mix+ordinary+norm):
                raise FloatingPointError('Nonfinite training interval through '+str(i))
            now=time.monotonic()
            span=slice(ACC*previous,ACC*i)
            n=int(data.schedule['labels'][span].sum())
            used=int(data.schedule['used'][span].sum())
            denom=(i-previous)*owner.world
            elapsed=past+now-t_start
            if owner.master:
                row=dict(step=i,lr=lr,nats=mix/n,disabled=ordinary/n,objective=loss/denom,
                         grad=norm/denom,seconds=elapsed,positions=used,labels=n,
                         rate=used/(now-last),mean_allocated=i*PACK*ACC/elapsed)
                state['curve'].append(row)
                write(root/'curve.json',state['curve'])
                print('update',i,n,round(row['nats'],5),round(row['grad'],4),round(lr*1e6,3),
                      round(row['rate']),round(row['mean_allocated']),flush=True)
            interval.zero_()
            previous=i
            last=now
        if evaluate:
            opt.zero_grad(set_to_none=True)
            stats=assess(owner,module,dev)
            devices=owner.usage()
            if owner.master:
                prior=state['best']
                better=prior is None or stats['nats']<prior['nats']
                record=dict(step=i,**stats)
                if i==data.steps or (shared and better):
                    record.update(export(module,arm,i))
                    record['retained_language']=measure_text(module.language,base)
                if better:
                    state['best']=record
                state['validation'].append(record)
                state.update(step=i,seconds=past+time.monotonic()-t_start)
                notes.update(last_step=i,latest=energy(owner.gpus),devices=devices)
                atomic_state(restart,dict(**state,model=module.state_dict(),optimizer=opt.state_dict()))
                write(root/'progress.json',state)
                print('validation',arm,i,record['nats'],record['disabled'],'best',state['best']['step'],
                      'seconds',state['seconds'],flush=True)
                if shared and better and prior:
                    exported(arm,prior['step']).unlink(missing_ok=True)
            owner.barrier()
    if owner.master:
        final=state['validation'][-1]
        chosen=select_shared(state['best'],final) if shared else final
        assert sha(exported(arm,chosen['step']))==chosen['weights']
        assert sum(x['labels'] for x in state['curve'])==data.card['labels']
        assert sum(x['positions'] for x in state['curve'])==data.card['training_positions']
        notes.update(end=energy(owner.gpus),wall=time.monotonic()-started)
        write(dest,dict(**state,selected=chosen,arm=arm,counts=data.card,stage=stage,
                    parameters=parts,seed=SEED,config=asdict(module.language.cfg),resume_sha256=sha(restart)))
        print('complete',arm,sha(dest),chosen['weights'],chosen['step'],chosen['nats'],flush=True)
    owner.barrier()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=ARM)
    with job(fraction=.607) as worker:
        train(worker,p.parse_args().arm)
