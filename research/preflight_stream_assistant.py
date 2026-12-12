"""Compare packed training with independent episodes, then with one-card gradients."""
import gc
import hashlib
import os
from pathlib import Path
import time

import torch

from research.stream_legend import read,write,sha
from research.stream_packs import StreamPacks,PACK,ACC,pack
from research.stream_objective import separate,costs,weighted,packed_hidden
from research.train_stream_assistant import (job,energy,method_pins,parent,initialize,
    optimizer,backwards,update,learning_rate,PUBLIC,PREFLIGHT,SEED)


def difference(reference,actual):
    if set(actual)!=set(reference):
        raise ValueError('Missing gradients')
    parts={}
    for name,base in reference.items():
        out=actual[name]
        typ=name.split('.')[0]
        info=parts.setdefault(typ,dict(delta_squared=0.,reference_squared=0.,absolute=0.,tensors=0))
        error=out-base
        info['delta_squared']+=error.square().sum(dtype=torch.float64).item()
        info['reference_squared']+=base.square().sum(dtype=torch.float64).item()
        info['absolute']=max(info['absolute'],error.abs().max().item())
        info['tensors']+=1
    delta=sum(x['delta_squared'] for x in parts.values())
    scale=sum(x['reference_squared'] for x in parts.values())
    for values in parts.values():
        values['relative']=(values['delta_squared']/values['reference_squared'])**.5
    return dict(relative=(delta/scale)**.5,parts=parts)


def gradient(module):
    return {n:v.grad.detach().to('cpu',copy=True) for n,v in module.named_parameters()}


def subset(data,device,width=2048):
    # Require at least one masked pad and two actual episodes.
    index=data.addresses(0)
    use=data.memory.widths[index].cumsum()
    n=int((use<width).sum())
    if n<2:
        raise ValueError('Not enough episodes for independent test')
    return pack(index[:n],data.memory,device,width),n


def independent(module,batch,episodes):
    net=module.language
    address=module.address
    n=int((batch.targets>=0).sum())
    denominator=float(batch.weight.double().sum())
    def run(slow):
        module.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if slow:
                m,p,hidden=separate(net,address,batch)
            else:
                m,p=costs(net,address,batch)
                with torch.no_grad():
                    hidden=packed_hidden(net,batch,net.dic())
            val=weighted(m,p,batch.weight,denominator,address is not None)
        val.backward()
        return m.detach(),p.detach(),hidden.detach(),gradient(module),float(val.detach())
    a,b,h,g,r=run(True)
    x,y,k,j,s=run(False)
    detail=difference(g,j)
    del g,j
    module.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        end=int(batch.cumulative[1])
        changed=batch.ids.clone()
        changed[:end]=(changed[:end]+27)%net.cfg.vocabulary
        different=batch._replace(ids=changed)
        ha=packed_hidden(net,different,net.dic())
        mx,my=costs(net,address,different)
        if torch.equal(ha[:end],k[:end]):
            raise RuntimeError('Perturbation did not change hidden states')
    err=float((x-a).abs().sum()/n)
    gen=float((y-b).abs().sum()/n)
    split=int(batch.cumulative[episodes])
    result=dict(episodes=episodes,input_positions=split,labels=n,padding=len(x)-split,
        mean_absolute_cost=err,mean_absolute_plain_cost=gen,objective=abs(s-r),
        reference_objective=r,packed_objective=s,relative_state_error=float((h-k).norm()/h.norm()),
        gradient=detail,isolated=all(torch.equal(i[end:],ii[end:]) for i,ii in ((k,ha),(x,mx),(y,my))),
        missing_position_loss=float(x[batch.targets<0].abs().sum()),
        identity=hashlib.sha256(b''.join(t.cpu().numpy().tobytes() for t in batch)).hexdigest())
    print('independent',result,flush=True)
    if (not result['isolated'] or result['missing_position_loss'] or
        not max(err,gen,abs(s-r))<.025 or not detail['relative']<.06):
        raise RuntimeError('Independent gradient or isolation requirement failed')
    return result


def trial(owner,origin,arm):
    address=arm=='address'
    stage='matched' if address else 'shared'
    data=StreamPacks(stage,check=owner.master)
    model=initialize(origin,address,owner.device)
    owner.barrier()
    if owner.master:
        print('trial',arm,data.steps,'first eight IDs',data.addresses(0)[:8].tolist(),flush=True)
        check=independent(model,*subset(data,owner.device))
        model.zero_grad(set_to_none=True)
        v=backwards(model,data,0,0,1,owner.device)
        one=gradient(model)
        model.zero_grad(set_to_none=True)
    owner.barrier()
    opt=optimizer(model)
    ddp=owner.distribute(model,bucket_cap_mb=32,broadcast_buffers=False)
    actual=owner.sum(backwards(ddp,data,0,owner.rank,owner.world,owner.device))
    if owner.master:
        actual[0]/=owner.world
        deviation=difference(one,gradient(model))
        del one
        print('distributed gradient',deviation,flush=True)
        if not deviation['relative']<.01 or not torch.allclose(actual,v,atol=.002,rtol=.001):
            raise RuntimeError('Inconsistent distributed training')
    before=model.language.out_norm.weight.detach().clone()
    if address:
        prior=model.address.gate.weight.detach().clone()
    torch.cuda.synchronize()
    owner.barrier()
    clock=time.monotonic()
    rows=[]
    for i in range(1,33):
        stats=update(owner,model,ddp,opt,data,i,learning_rate(i,data.steps,not address))
        rows.append(stats)
        if i==4:
            torch.cuda.synchronize()
            work=time.monotonic()
    values=owner.sum(torch.stack(rows))
    torch.cuda.synchronize()
    now=time.monotonic()
    devices=owner.usage()
    if not torch.isfinite(values).all() or torch.equal(before,model.language.out_norm.weight):
        raise FloatingPointError('No valid optimization')
    if address and torch.equal(prior,model.address.gate.weight):
        raise RuntimeError('Head was not updated')
    weight=hashlib.sha256(model.language.out_norm.weight.detach().cpu().numpy().tobytes()).hexdigest()
    if len(set(owner.objects(weight)))!=1:
        raise RuntimeError('Ranks disagree after training')
    sample=owner.objects(float(values[-1,0]/owner.world))
    seconds=now-work
    if owner.master:
        response=dict(independent=check,distributed=deviation,serial_totals=v.tolist(),
            parallel_totals=actual.tolist(),world=owner.world,steps=len(rows),
            first_step_ids=data.addresses(0)[:8].tolist(),last_nll=sample[0],
            last_norm_digest=weight,total_seconds=now-clock,seconds_after_four=seconds,
            positions_per_second=int(data.schedule['used'][4*ACC:len(rows)*ACC].sum())/seconds,
            projected_update_seconds=data.steps*seconds/(len(rows)-4),devices=devices)
        print('preflight',arm,response['positions_per_second'],devices,flush=True)
        return response


def main(owner):
    if PREFLIGHT.exists():
        raise FileExistsError(PREFLIGHT)
    if owner.world!=2:
        raise ValueError('Preflight requires two available cards')
    started=time.monotonic()
    meter=energy(owner.gpus) if owner.master else None
    pins=method_pins()
    origin=parent('shared')
    if any(p!=(pins,origin) for p in owner.objects((pins,origin))):
        raise RuntimeError('Worker inputs disagree')
    rows={}
    for arm in ('ordinary','address'):
        torch.cuda.reset_peak_memory_stats()
        rows[arm]=trial(owner,origin,arm)
        owner.barrier()
        gc.collect()
        torch.cuda.empty_cache()
    if owner.master:
        # Never save trial states, including optimizer moments.
        if method_pins()!=pins or parent('shared')!=origin:
            raise ValueError('Inputs changed during the trial')
        write(PREFLIGHT,dict(inputs=pins,passed=True,seed=SEED,shape=PACK,accumulation=ACC,
            invocation=os.environ.get('INVOCATION_ID'),world=owner.world,origin=origin,arms=rows,
            seconds=time.monotonic()-started,board_start=meter,board_end=energy(owner.gpus)))
        print('complete',sha(PREFLIGHT),flush=True)
    owner.barrier()


if __name__=='__main__':
    with job(fraction=.607) as runner:
        main(runner)
