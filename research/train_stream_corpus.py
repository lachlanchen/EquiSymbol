"""Start or resume one 79.5M bilingual run on a single card or two local cards."""
from contextlib import nullcontext
from copy import deepcopy
import ctypes
from dataclasses import asdict
import hashlib
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from radial.stream_language import StreamLM
from research.pilot_stream import architecture,TrainStep
from research.stream_runtime import job,atomic_state
from research.stream_shape import ShapeDictionary,FOLDER as SHAPE,PUB as SHAPE_RESULT
from research.stream_legend import EVIDENCE,read,sha,write
from research.stream_mixture import BASE,PUBLIC,SOURCES,SEED,B,L,STEPS,FIRST,data,batch,authenticate,raw

MB=16
INIT=9123621
INTERVAL=1024
MILESTONES=(1024,8192,32768,57344,FIRST,81920,STEPS)
SCRIPTS=('radial/stream_language.py','radial/stream_codec.py',
         *('research/'+s+'.py' for s in ('stream_runtime','pilot_stream','stream_kernels',
             'stream_shape','stream_mixture','train_stream_corpus')))


def energy(ids):
    """Read cumulative physical board energy at a boundary, including other workloads."""
    try:
        lib=ctypes.CDLL('libnvidia-ml.so.1')
        def check(status):
            if status:
                raise OSError('nvml status '+str(status))
        check(lib.nvmlInit_v2())
        values=[]
        try:
            for i in ids:
                handle=ctypes.c_void_p()
                counter=ctypes.c_ulonglong()
                name=ctypes.create_string_buffer(96)
                check(lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i),ctypes.byref(handle)))
                check(lib.nvmlDeviceGetUUID(handle,name,len(name)))
                check(lib.nvmlDeviceGetTotalEnergyConsumption(handle,ctypes.byref(counter)))
                values.append(dict(id=i,uuid=name.value.decode(),millijoules=counter.value))
        finally:
            lib.nvmlShutdown()
        return dict(time=time.time(),boards=values)
    except (AttributeError,OSError) as e:
        return dict(time=time.time(),error=str(e))


def rate(step):
    warm=1024
    return .0008*min(step/warm,.54+.46*math.cos(math.pi*(max(0,step-warm)/(STEPS-warm))))


def optimizer(net,lr):
    wd=[p for p in net.parameters() if p.ndim>=2]
    other=[p for p in net.parameters() if p.ndim<2]
    return torch.optim.AdamW([dict(params=wd,weight_decay=.1),dict(params=other,weight_decay=0.)],
                             lr=lr,betas=(.9,.95),fused=wd[0].is_cuda)


def controls():
    pins={path:sha(path) for path in SCRIPTS}
    for f in (PUBLIC/'mixture.json',EVIDENCE/'corpus-plan.md',EVIDENCE/'pilot/card1.json',
              EVIDENCE/'pilot/card2.json',SHAPE_RESULT/'assets.json',SHAPE_RESULT/'decision.json',
              SHAPE_RESULT/'result.json',SHAPE_RESULT/'check.json'):
        pins[str(f)]=sha(f)
    selection=read(SHAPE_RESULT/'decision.json')
    assert selection['select'] in ('plain','shape')
    assert read(SHAPE_RESULT/'result.json')['decision']==sha(SHAPE_RESULT/'decision.json')
    assert read(SHAPE_RESULT/'check.json')['selected']==selection['select']
    assert read(SHAPE_RESULT/'assets.json')['weights']==sha(SHAPE/'atlas.npz')
    return selection['select'],pins


def validation():
    batches={}
    index={}
    for i,g in enumerate(SOURCES):
        v=raw(g,'dev')
        n=(len(v)-1)//L
        starts=np.random.default_rng(SEED+123+i).permutation(n)[:32]*L
        if not len(starts):
            raise ValueError('Insufficient development data '+g)
        block=v[starts[:,None]+np.arange(L+1)]
        batches[g]=torch.from_numpy(block)
        index[g]=dict(starts=starts.tolist(),targets=len(starts)*L,sha=hashlib.sha256(block.tobytes()).hexdigest())
    return batches,index


@torch.no_grad()
def measure(net,dev):
    net.eval()
    values={}
    device=next(net.parameters()).device
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for g,seq in dev.items():
            totals=torch.zeros((),device=device)
            for small in seq.split(4):
                s=small.to(device,dtype=torch.int64)
                logits=net(s[:,:-1]).flatten(0,1).float()
                totals+=F.cross_entropy(logits,s[:,1:].flatten(),reduction='sum')
                del logits
            values[g]=totals/(len(seq)*L)
    v=torch.stack(list(values.values())).tolist()
    assert all(math.isfinite(x) for x in v)
    net.train()
    return dict(loss=math.fsum(v)/len(v),per_source=dict(zip(values,v)))


def state_path(i):
    return BASE/'checkpoints'/f'language-{i:06d}.safetensors'


@torch.no_grad()
def export(net,ids,i):
    """Fold only a disposable copy of the shape module. Training weights stay intact."""
    net.eval()
    prior=net.dic
    if isinstance(prior,ShapeDictionary):
        before=net(ids)
        net.dic=deepcopy(prior).fold()
        assert torch.equal(prior(),net.dic()) and torch.equal(before,net(ids))
        del before
    path=state_path(i)
    path.parent.mkdir(exist_ok=True)
    tmp=path.with_suffix('.tmp')
    save_file(net.state_dict(),str(tmp))
    os.replace(tmp,path)
    p=net.parameters_by_part()
    net.dic=prior
    net.train()
    return dict(step=i,file=path.name,weights=sha(path),parameters=p,source_shape=isinstance(prior,ShapeDictionary))


def choose(best,final):
    return final if final['loss']<=best['loss']+.02 else best


def restore_or_init(path,net,opt,pins):
    if not path.exists():
        return dict(step=0,curve=[],evaluations=[],best=None,seconds=0.,sessions=[],pins=pins)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['pins']!=pins:
        raise ValueError('Resume inputs differ')
    if saved['step']%INTERVAL or saved['step']>STEPS:
        raise ValueError('Interrupted state is not a checkpoint')
    net.load_state_dict(saved.pop('model'))
    opt.load_state_dict(saved.pop('optimizer'))
    return saved


def train(owner):
    stamp=time.time()
    started=time.monotonic()
    meter=energy(owner.gpus) if owner.master else None
    dest=PUBLIC/'result.json'
    if dest.exists():
        raise FileExistsError(dest)
    card=read(PUBLIC/'mixture.json')
    mode,pins=controls()
    if owner.master:
        authenticate(card)
    owner.barrier()
    torch.manual_seed(INIT)
    order=np.load(BASE/'positions.npy',mmap_mode='r')
    assert order.shape==(STEPS,B)
    corpora=data()
    ranking=torch.from_numpy(np.load(BASE/'ranking.npz')['rank'])
    model=StreamLM(architecture(),ranking)
    if mode=='shape':
        model.dic=ShapeDictionary(model.dic,torch.from_numpy(np.load(SHAPE/'atlas.npz')['shape']))
    dev,sources=validation()
    assert len({k for k in owner.objects(hashlib.sha256(repr((pins,sources)).encode()).hexdigest())})==1
    model.to(owner.device)
    opt=optimizer(model,rate(1))
    checkpoint=BASE/'resume.pt'
    state=restore_or_init(checkpoint,model,opt,pins)
    first=state['step']
    past=state['seconds']
    session=dict(start_step=first,time=stamp,start=meter,world=owner.world,
                 run=os.environ.get('INVOCATION_ID'),torch=str(torch.__version__),cuda=str(torch.version.cuda))
    if owner.master:
        if state['best'] is not None:
            assert sha(state_path(state['best']['step']))==state['best']['weights']
        state['sessions'].append(session)
        write(PUBLIC/('initial.json' if first==0 else f'resume-{first}.json'),dict(pins=pins,validation=sources,seed=INIT,mode=mode,config=asdict(model.cfg),
              training_parameters=sum(p.numel() for p in model.parameters()),session=session))
        print('start',first,mode,STEPS,model.parameters_by_part(),time.monotonic()-started,flush=True)
    # Only the lead worker writes checkpoints. DDP synchronizes the actual model state.
    ddp=owner.distribute(TrainStep(model,True),bucket_cap_mb=32,broadcast_buffers=False)
    assert B%(owner.world*MB)==0
    n_micro=B//(owner.world*MB)
    torch.cuda.reset_peak_memory_stats()
    interval=torch.zeros(2,device=owner.device)
    owner.barrier()
    torch.cuda.synchronize()
    t_start=t0=time.monotonic()
    j0=first
    for i in range(first+1,STEPS+1):
        lr=rate(i)
        for group in opt.param_groups:
            group['lr']=lr
        opt.zero_grad(set_to_none=True)
        indices=order[i-1].reshape(n_micro,owner.world,MB)[:,owner.rank].ravel()
        # Host bytes are never shared with an outstanding asynchronous DMA write.
        pack=torch.from_numpy(batch(corpora,indices)).to(owner.device,dtype=torch.int64)
        for j,s in enumerate(pack.split(MB)):
            with (ddp.no_sync() if j+1<n_micro else nullcontext()):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=ddp(s[:,:-1],s[:,1:])/n_micro
                loss.backward()
            interval[0]+=loss.detach()
        interval[1]+=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if i%64==0 or i in (4,16):
            loss,grad=(owner.sum(interval)/((i-j0)*owner.world)).tolist()
            if not math.isfinite(loss+grad):
                raise RuntimeError('Non-finite update interval ending '+str(i))
            now=time.monotonic()
            elapsed=past+(now-t_start)
            recent=(i-j0)*B*L/(now-t0)
            j0=i
            t0=now
            interval.zero_()
            if owner.master:
                state['curve'].append(dict(step=i,lr=lr,nats=loss,grad=grad,elapsed=elapsed,rate=recent))
                print(i,i*B*L,round(loss,5),round(grad,5),round(lr*1e6,2),round(recent),
                      round(i*B*L/elapsed),flush=True)
                write(BASE/'curve.json',state['curve'])
        if i%INTERVAL==0:
            devices=owner.usage()
            if owner.master:
                stats=measure(model,dev)
                prev=state['best']
                improve=prev is None or stats['loss']<prev['loss']
                row=dict(step=i,**stats)
                if i in MILESTONES or improve:
                    row.update(export(model,pack[:1,:L],i))
                    if improve:
                        state['best']=row
                state['evaluations'].append(row)
                tick=energy(owner.gpus)
                session.update(last_step=i,latest=tick,devices=devices)
                state.update(step=i,seconds=past+time.monotonic()-t_start)
                atomic_state(checkpoint,dict(**state,model=model.state_dict(),optimizer=opt.state_dict()))
                write(BASE/'progress.json',dict(step=i,curve=state['curve'],evaluations=state['evaluations'],
                    sessions=state['sessions'],seconds=state['seconds'],best=state['best']))
                print('development',i,round(stats['loss'],7),'best',state['best']['step'],tick,flush=True)
                if improve and prev and prev['step'] not in MILESTONES:
                    state_path(prev['step']).unlink(missing_ok=True)
            owner.barrier()
    if owner.master:
        last=state['evaluations'][-1]
        chosen=choose(state['best'],last)
        assert sha(state_path(chosen['step']))==chosen['weights']
        assert all(state_path(n).exists() for n in MILESTONES)
        session.update(end=energy(owner.gpus),total_wall=time.monotonic()-started)
        result=dict(**state,initialization=INIT,mixture=sha(PUBLIC/'mixture.json'),targets=STEPS*B*L,
            selected=chosen,config=asdict(model.cfg),mode=mode,pretraining_parameters=sum(p.numel() for p in model.parameters()),
            validation=sources,kept=sorted({*MILESTONES,state['best']['step']}),resume_sha256=sha(checkpoint))
        write(dest,result)
        print('complete',sha(dest),chosen,flush=True)
    owner.barrier()


if __name__=='__main__':
    with job(fraction=.607) as worker:
        train(worker)
