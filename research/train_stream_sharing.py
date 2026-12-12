"""Parameter sharing across unequal symbol frequencies and repeated depths."""
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from radial.stream_codec import LIMIT,V
from radial.stream_language import LanguageConfig,StreamLM
from research.stream_legend import EVIDENCE,ROOT,sha,read,write
from research.stream_runtime import job

FOLDER=ROOT/"documents/minimind"
RUN=ROOT/"sharing"
PUB=EVIDENCE/"sharing"
N,T,B=4096,256,32
ARMS=("shared","tail","random","loop")
SEEDS=(8128,6773)


def ranks():
    freq=np.zeros(V,np.int64)
    data=np.memmap(FOLDER/"fit.u16",dtype="<u2",mode="r")
    for j in range(0,len(data),2000000):
        freq+=np.bincount(data[j:j+2000000],minlength=V)
    common=np.concatenate([np.arange(LIMIT,V),np.argsort(-freq[:LIMIT],kind="stable")])
    control=np.concatenate([np.arange(LIMIT,V),np.random.default_rng(1359).permutation(LIMIT)])
    return torch.tensor(common),torch.tensor(control),freq


def config(name):
    compact=name in ("tail","random")
    return LanguageConfig(width=384,heads=6,kv=3,hidden=1024,depth=8,context=T,
                     repeat=2 if name=="loop" else 0,tail=12288 if compact else 0,
                     tail_rank=192 if compact else 0)


def data(part):
    return torch.from_numpy(np.fromfile(FOLDER/(part+".u16"),dtype="<i2")).cuda()


def order(train,seed):
    loc=np.random.default_rng(727+seed).permutation((len(train)-1)//T)[:N*B]
    return torch.from_numpy(loc.reshape(N,B)*T)


@torch.no_grad()
def evaluate(net,source,uncommon,out):
    net.eval()
    values=[]
    for a in range(0,(len(source)-1)//T,B):
        n=min((len(source)-1)//T-a,B)
        sample=source[a*T:(a+n)*T+1].long()
        y=sample[1:].view(n,T)
        logits=net(sample[:-1].view(n,T))
        ll=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none")
        hit=logits.argmax(2)==y
        values.append(torch.stack([ll,hit.flatten(),uncommon[y.flatten()]]))
    losses=torch.cat(values,dim=1).cpu().numpy()
    np.save(out,losses)
    return dict(n=losses.shape[1],tail=int(losses[2].sum()),hit=int(losses[1].sum()),
                nll=float(losses[0].mean(dtype=np.float64)),
                strata=[float(losses[0,losses[2]==j].mean(dtype=np.float64)) for j in (0,1)],
                ledger=sha(out))


def fit(arm,seed,seq,offsets,perm,dev,uncommon):
    dest=RUN/(arm+"-"+str(seed))
    if (dest/"trained.json").exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    cfg=config(arm)
    net=StreamLM(cfg,perm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.1,betas=(.9,.95),fused=True)
    ix=torch.arange(T+1,device="cuda")
    history=[]
    torch.cuda.reset_peak_memory_stats()
    total=torch.zeros(2,device="cuda")
    torch.cuda.synchronize()
    start=time.monotonic()
    prev=0
    for i in range(1,N+1):
        opt.param_groups[0]["lr"]=.0009*min(i/256,.55+.45*math.cos(max(0,i-256)*math.pi/(N-256)))
        batch=seq[offsets[i-1,:,None]+ix].long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=net(batch[:,:-1],batch[:,1:])
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        total+=torch.stack([loss.detach(),g])
        if i in (32,128) or i%512==0:
            nll,grad=(total/(i-prev)).tolist()
            elapsed=time.monotonic()-start
            if not math.isfinite(nll+grad):
                raise ValueError("Non-finite training measurement")
            history.append(dict(step=i,loss=nll,grad=grad,seconds=elapsed))
            print(seed,arm,i,round(nll,5),round(grad,3),int(B*T*i/elapsed),flush=True)
            total.zero_()
            prev=i
    peak=torch.cuda.max_memory_allocated()
    out=dest/"model.safetensors"
    save_file(net.state_dict(),str(out))
    result=evaluate(net,dev,uncommon,dest/"dev.npy")
    item=dict(seed=seed,arm=arm,configuration=asdict(cfg),parameters=net.parameters_by_part(),
              weights=sha(out),peak=peak,history=history,tps=N*B*T/elapsed,dev=result)
    write(dest/"trained.json",item)
    print("dev",seed,arm,item["parameters"],result,flush=True)
    return item


def run(owner):
    if (PUB/"result.json").exists() or owner.world!=1:
        raise ValueError("Expect one fresh GPU owner")
    clock=time.monotonic()
    pins={p:sha(p) for p in ("research/train_stream_sharing.py","radial/stream_language.py",
          "research/stream_runtime.py","radial/stream_codec.py",
          "evidence/stream-v1/documents/minimind.json","evidence/stream-v1/compression-plan.md")}
    material=read(EVIDENCE/"documents/minimind.json")
    assert all(sha(FOLDER/k)==v for k,v in material["files"].items())
    train=data("fit")
    dev=data("dev")
    frequent,control,freq=ranks()
    uncommon=(frequent.argsort()>=4096).cuda()
    results=[]
    orders={}
    for j,seed in enumerate(SEEDS):
        starts=order(train,seed)
        orders[str(seed)]=hashlib.sha256(starts.numpy().tobytes()).hexdigest()
        offsets=starts.cuda()
        for arm in (ARMS if j==0 else ARMS[::-1]):
            path=RUN/(arm+"-"+str(seed))/"trained.json"
            item=fit(arm,seed,train,offsets,control if arm=="random" else frequent,dev,uncommon)
            results.append(item)
            write(RUN/"progress.json",dict(pins=pins,rows=results))
    select={}
    for arm in ARMS:
        pick=lambda name:sorted([r for r in results if r["arm"]==name],key=lambda r:r["seed"])
        gap=[x["dev"]["nll"]-y["dev"]["nll"] for x,y in zip(pick(arm),pick("shared"))]
        select[arm]=dict(delta=gap,params=pick(arm)[0]["parameters"]["total"],qualifies=max(gap)<=.03)
    choice=min([a for a in ARMS if select[a]["qualifies"]],key=lambda a:select[a]["params"])
    write(PUB/"selection.json",dict(dev=select,selected=choice,progress=sha(RUN/"progress.json")))
    test=data("test")
    for row in results:
        d=RUN/(row["arm"]+"-"+str(row["seed"]))
        from safetensors.torch import load_file
        assert sha(d/"model.safetensors")==row["weights"]
        net=StreamLM(config(row["arm"]))
        net.load_state_dict(load_file(str(d/"model.safetensors")))
        row["test"]=evaluate(net.cuda(),test,uncommon,d/"test.npy")
        del net
    write(PUB/"result.json",dict(pins=pins,seeds=SEEDS,arms=ARMS,steps=N,batch=B,context=T,
          frequency_sha=hashlib.sha256(freq.tobytes()).hexdigest(),
          orders=orders,selection=sha(PUB/"selection.json"),results=results,
          device=owner.usage(),seconds=time.monotonic()-clock))
    print("closed",choice,sha(PUB/"result.json"))


if __name__=="__main__":
    with job(fraction=.49) as run_owner:
        run(run_owner)
