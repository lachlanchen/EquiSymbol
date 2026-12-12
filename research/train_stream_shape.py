"""Matched visual-key tests on the full two-card language architecture."""
from contextlib import nullcontext
from dataclasses import asdict
import gc
import hashlib
import math
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from research.stream_legend import ROOT,EVIDENCE,sha,read,write
from research.stream_shape import SETS,DOC,PUB,FOLDER,ShapeDictionary
from research.pilot_stream import architecture,StreamLM,TrainStep
from research.stream_runtime import job,atomic_state

N=1536
BATCH=64
T=1024
MB=16
SEEDS=(157,619)
ARMS=("plain","shape","permuted")


def inputs(seed):
    rng=np.random.default_rng(seed+36439)
    blocks=np.empty((N*BATCH,T+1),dtype=np.int16)
    pos=rng.permutation(len(blocks))
    source_ids=np.empty((len(blocks),2),np.int64)
    a=0
    for n,(name,units) in enumerate(zip(SETS,(2,3,3),strict=True)):
        x=np.memmap(DOC/name/"fit.u16",dtype="<i2",mode="r")
        k=len(blocks)*units//8
        starts=rng.permutation((len(x)-1)//T)[:k]*T
        targets=pos[a:a+k]
        for i in range(0,k,256):
            blocks[targets[i:i+256]]=x[starts[i:i+256,None]+np.arange(T+1)]
        source_ids[targets,0]=n
        source_ids[targets,1]=starts
        a+=k
    assert a==len(blocks)
    return torch.from_numpy(blocks.reshape(N,BATCH,T+1)),dict(
        blocks=hashlib.sha256(source_ids.tobytes()).hexdigest(),
        symbols=hashlib.sha256(blocks.tobytes()).hexdigest())


def net_for(seed,mode,data):
    torch.manual_seed(seed)
    model=StreamLM(architecture(),torch.from_numpy(data["order"]))
    if mode!="plain":
        x=data["shape"]
        if mode=="permuted":
            x=x[data["control"]]
        model.dic=ShapeDictionary(model.dic,torch.from_numpy(x))
    return model


@torch.no_grad()
def measure(model,han,split,dest):
    model.eval()
    stats={}
    for name in SETS:
        x=torch.from_numpy(np.fromfile(DOC/name/(split+".u16"),dtype="<i2")).cuda().long()
        k=(len(x)-1)//T
        values=[]
        for i in range(0,k,8):
            a=x[i*T:min(k,i+8)*T+1]
            y=a[1:]
            z=model(a[:-1].view(-1,T)).flatten(0,1)
            nll=F.cross_entropy(z,y,reduction="none")
            values.append(torch.stack((nll,y==z.argmax(1),han[y])))
        arr=torch.cat(values,dim=1).cpu().numpy()
        file=dest/(name+"-"+split+".npy")
        np.save(file,arr)
        mask=arr[2].astype(bool)
        loss=arr[0].astype(np.float64)
        stats[name]=dict(n=len(loss),han=int(mask.sum()),hit=int(arr[1].sum()),loss=float(loss.mean()),
                         per_stratum=[float(loss[m].mean()) if m.any() else None for m in (mask,~mask)],
                         sha=sha(file))
    return dict(sets=stats,loss=sum(x["loss"] for x in stats.values())/len(stats))


def train(owner,pack,data,kind,seed,pins,order):
    work=FOLDER/f"{seed}-{kind}"
    work.mkdir(parents=True,exist_ok=True)
    receipt=work/"trained.json"
    if receipt.exists():
        result=read(receipt)
        assert result["pins"]==pins and result["order"]==order
        assert result["weights"]==sha(work/"model.safetensors")
        return result
    net=net_for(seed,kind,data).to(owner.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,betas=(.9,.95),weight_decay=.1,fused=True)
    checkpoint=work/"last.pt"
    first=0
    spent=0.
    history=[]
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert state["pins"]==pins and state["order"]==order
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        first=state["step"]
        history,spent=state["history"],state["seconds"]
        del state
    initial=sum(w.numel() for w in net.parameters())
    ddp=owner.distribute(TrainStep(net,True),bucket_cap_mb=32,broadcast_buffers=False)
    values=torch.zeros(2,device=owner.device)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    last=first
    start=time.perf_counter()
    for i in range(first+1,N+1):
        lr=.0007*min(i/128,.55+.45*math.cos(max(0,i-128)*math.pi/(N-128)))
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        m=BATCH//(owner.world*MB)
        for j in range(m):
            ix=(j*owner.world+owner.rank)*MB
            seq=pack[i-1,ix:ix+MB].long()
            with (ddp.no_sync() if j+1<m else nullcontext()):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=ddp(seq[:,:T],seq[:,1:])/m
                loss.backward()
            values[0]+=loss.detach()
        values[1]+=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if i%96==0 or i in (8,32):
            a,b=(owner.sum(values)/((i-last)*owner.world)).tolist()
            if not math.isfinite(a+b):
                raise RuntimeError("Nonfinite model state")
            seconds=spent+time.perf_counter()-start
            history.append(dict(step=i,lr=lr,nats=a,gradient=b,elapsed=seconds))
            if owner.master:
                print(seed,kind,i,round(a,6),round(b,4),round(i*BATCH*T/seconds),flush=True)
                write(work/"curve.json",history)
                if i%768==0 and i<N:
                    atomic_state(checkpoint,dict(pins=pins,order=order,history=history,seconds=seconds,
                                step=i,model=net.state_dict(),optimizer=opt.state_dict()))
            owner.barrier()
            values.zero_()
            last=i
    peak=owner.usage()
    del ddp,opt
    if owner.master:
        net.eval()
        with torch.no_grad():
            x=pack[0,:1,:T].long()
            original=net(x)
            keys=net.dic()
            if kind!="plain":
                net.dic=net.dic.fold()
            after=net(x)
            if not torch.equal(original,after) or not torch.equal(keys,net.dic()):
                raise RuntimeError("Changing the additive parameterization changed the predictor")
        dest=work/"model.safetensors"
        save_file(net.state_dict(),str(dest))
        score=measure(net,torch.tensor(data["han"],device=owner.device),"dev",work)
        item=dict(seed=seed,arm=kind,order=order,weights=sha(dest),dev=score,parameters=initial,
                  exported=net.parameters_by_part(),steps=N,seconds=history[-1]["elapsed"],
                  device=peak,fold_equal=True,logits=after.numel(),history=history,pins=pins)
        write(receipt,item)
        print("dev",seed,kind,score["loss"],sha(receipt),flush=True)
    owner.barrier()
    del net
    gc.collect()
    torch.cuda.empty_cache()
    return read(receipt)


def main(owner):
    if (PUB/"result.json").exists() or owner.world!=2:
        raise ValueError("Require two devices and no previous release")
    begin=time.perf_counter()
    assets=read(PUB/"assets.json")
    assert assets["weights"]==sha(FOLDER/"atlas.npz")
    assert assets["train_code"]==sha("research/stream_shape.py")
    assert assets["protocol"]==sha(EVIDENCE/"shape-plan.md")
    assert read(EVIDENCE/"sharing/verified.json")["selection"]=="tail"
    pins={f:sha(f) for f in ("radial/stream_language.py","radial/stream_codec.py",
        "research/stream_runtime.py","research/pilot_stream.py","research/stream_kernels.py",
        "research/stream_shape.py","research/train_stream_shape.py",
        "evidence/stream-v1/shape/assets.json","evidence/stream-v1/shape-plan.md",
        "evidence/stream-v1/pilot/card1.json","evidence/stream-v1/pilot/card2.json")}
    for name in SETS:
        report=EVIDENCE/"documents"/(name+".json")
        assert assets["inputs"][name]==sha(report)
        if owner.master:
            assert all(sha(DOC/name/k)==d for k,d in read(report)["files"].items())
    owner.barrier()
    data=dict(np.load(FOLDER/"atlas.npz"))
    results=[]
    for index,seed in enumerate(SEEDS):
        seq,order=inputs(seed)
        assert len({h["symbols"] for h in owner.objects(order)})==1
        seq=seq.to(owner.device)
        for name in (ARMS[::-1] if index else ARMS):
            results.append(train(owner,seq,data,name,seed,pins,order))
        del seq
    if owner.master:
        d={name:[next(r["dev"]["loss"] for r in results if r["arm"]==name and r["seed"]==s)
                 for s in SEEDS] for name in ARMS}
        better=all(z<x and z<y for x,y,z in zip(d["plain"],d["permuted"],d["shape"],strict=True))
        gain=float(np.mean(d["plain"])-np.mean(d["shape"]))
        selected="shape" if better and gain>=.003 else "plain"
        write(PUB/"decision.json",dict(dev=d,select=selected,gain=gain,seeds=SEEDS,
                    pins=pins,weights=[r["weights"] for r in results]))
        print("decision",selected,gain,flush=True)
        for item in results:
            work=FOLDER/f"{item['seed']}-{item['arm']}"
            model=StreamLM(architecture()).to(owner.device)
            assert sha(work/"model.safetensors")==item["weights"]
            model.load_state_dict(load_file(str(work/"model.safetensors")))
            item["test"]=measure(model,torch.tensor(data["han"],device=owner.device),"test",work)
            del model
        write(PUB/"result.json",dict(pins=pins,records=results,shape=asdict(architecture()),
                    updates=N,batch=BATCH,length=T,decision=sha(PUB/"decision.json"),
                    seconds=time.perf_counter()-begin))
        print("closed",sha(PUB/"result.json"),flush=True)
    owner.barrier()


if __name__=="__main__":
    with job(fraction=.607) as run:
        main(run)
