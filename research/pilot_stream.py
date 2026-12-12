"""Throwaway matched full-width steps on the two available device configurations."""
from contextlib import nullcontext
from dataclasses import asdict
import gc
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_language import LanguageConfig,StreamLM
from research.stream_kernels import objective
from research.stream_legend import EVIDENCE,ROOT,sha,read,write
from research.stream_runtime import job
from research.train_stream_sharing import ranks

WORK=ROOT/"pilot"
SEED=587731
B,T=64,1024
PUBLIC=EVIDENCE/"pilot"


def architecture():
    return LanguageConfig(width=640,heads=10,kv=5,hidden=1728,depth=16,
                          context=T,tail=12288,tail_rank=320)


class TrainStep(nn.Module):
    def __init__(self,net,fused):
        super().__init__()
        self.net=net
        self.fused=fused

    def forward(self,x,y):
        return (objective(self.net,x,y) if self.fused else self.net(x,y))


def data():
    source=ROOT/"documents/minimind/fit.u16"
    assert sha(source)==read(EVIDENCE/"documents/minimind.json")["files"]["fit.u16"]
    values=np.memmap(source,mode="r",dtype="<i2")
    chosen=np.random.default_rng(SEED).permutation((len(values)-1)//T)[:64*B]*T
    return torch.from_numpy(values[chosen[:,None]+np.arange(T+1)].reshape(64,B,T+1))


def update_check(net,world,arm):
    path=WORK/(arm+".pt")
    if world==1:
        torch.save({k:p.grad.cpu() for k,p in net.named_parameters()},path)
        return dict(sha=sha(path))
    parent=read(PUBLIC/"card1.json")["measurements"][arm]["gradient"]
    assert sha(path)==parent["sha"]
    old=torch.load(path,map_location="cpu",weights_only=True)
    diff,den=0.,0.
    largest=0.
    for k,p in net.named_parameters():
        base=old.pop(k)
        delta=(base-p.grad.cpu())
        diff+=float(delta.square().sum())
        den+=float(base.square().sum())
        largest=max(largest,float(delta.abs().max()))
    assert not old
    result=dict(reference=parent["sha"],relative=math.sqrt(diff/den),maximum=largest)
    if not result["relative"]<.01:
        raise RuntimeError(result)
    return result


def measure(owner,pack,perm,fused,micro,steps):
    torch.manual_seed(SEED)
    cfg=architecture()
    model=StreamLM(cfg,perm).to(owner.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,betas=(.9,.95),weight_decay=.1,fused=True)
    ddp=owner.distribute(TrainStep(model,fused),bucket_cap_mb=32)
    c=B//(owner.world*micro)
    assert c*owner.world*micro==B
    tag=("fast-" if fused else "torch-")+str(micro)
    if owner.master:
        print(tag,model.parameters_by_part(),flush=True)
    cost=[]
    history=[]
    initial={}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.0005*min(1,(step+1)/14)
        t=time.perf_counter()
        loss=torch.zeros((),device=owner.device)
        for i in range(c):
            offset=(i*owner.world+owner.rank)*micro
            sample=pack[step,offset:offset+micro].long()
            last=i==c-1
            with (nullcontext() if last or owner.world==1 else ddp.no_sync()):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    value=ddp(sample[:,:T],sample[:,1:])/c
                value.backward()
            loss+=value.detach()
        loss=owner.sum(loss)/owner.world
        if step==0:
            if owner.master:
                initial=update_check(model,owner.world,tag)
            owner.barrier()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        loss,g=loss.item(),grad.item()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        if step>=3:
            cost.append(elapsed)
        if not math.isfinite(loss+g):
            raise RuntimeError("Non-finite pilot")
        if owner.master and (step<4 or step%8==7 or step==steps-1):
            print(tag,step+1,round(loss,6),round(g,3),round(elapsed,4),
                  round(B*T/elapsed),torch.cuda.max_memory_allocated(),flush=True)
        history.append([step+1,loss,g,elapsed])
    durations=owner.objects(cost)
    times=np.max(durations,axis=0)
    result=dict(gradient=initial,parameters=model.parameters_by_part(),micro=micro,
                updates=steps,history=history,devices=owner.usage(),accumulation=c,
                seconds=float(times.sum()),targets=len(times)*B*T,tps=float(B*T/times.mean()))
    del ddp,model,opt
    gc.collect()
    torch.cuda.empty_cache()
    return tag,result


def pilot(owner):
    pins={f:sha(f) for f in ("research/pilot_stream.py","research/stream_runtime.py",
        "research/stream_kernels.py","radial/stream_language.py","evidence/stream-v1/kernel-check.json",
        "evidence/stream-v1/sharing/verified.json","evidence/stream-v1/documents/minimind.json",
        "evidence/stream-v1/kernel-plan.md","research/train_stream_sharing.py")}
    assert read(EVIDENCE/"kernel-check.json")["passed"]
    dest=PUBLIC/f"card{owner.world}.json"
    if dest.exists():
        raise FileExistsError(dest)
    WORK.mkdir(exist_ok=True,parents=True)
    order=data()
    digest=hashlib.sha256(order.numpy().tobytes()).hexdigest()
    order=order.to(owner.device)
    perm,_,_=ranks()
    report={}
    if owner.world==2:
        result=read(PUBLIC/"card1.json")
        assert pins==result["bindings"] and result["order"]==digest
    for mode,micro,n in ((False,8,9),(True,8,20),(True,16,36)):
        tag,r=measure(owner,order,perm,mode,micro,n)
        report[tag]=r
        if owner.master:
            print("complete",tag,round(r["tps"]),r["gradient"],flush=True)
    if owner.master:
        cost={k:v["history"][0][1] for k,v in report.items()}
        drift=max(cost.values())-min(cost.values())
        assert drift<.002,drift
        use=report["fast-8"]["tps"]>report["torch-8"]["tps"] or (
          report["fast-8"]["devices"][0]["peak"]<report["torch-8"]["devices"][0]["peak"])
        assert use
        write(dest,dict(bindings=pins,order=digest,configuration=asdict(architecture()),
                       global_targets=B*T,drift=drift,measurements=report,discarded=True))
        print("closed",sha(dest))
    owner.barrier()


if __name__=="__main__":
    with job(fraction=.607) as run:
        pilot(run)
