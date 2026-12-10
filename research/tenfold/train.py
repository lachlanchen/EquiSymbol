"""Run the frozen training schedule serially on a single visible GPU."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from radial.story_common import COMMON
from radial.story_runtime import load
from radial.tenfold import TenfoldLM
from research.chat_assets import checksum
from research.extended.data import ROOT
from research.extended.train import BATCH, CONTEXT, SEED, STEPS
from research.story.data import Codec, BOUNDARY, key
from research.story.train import development, release, write
from research.tenfold.data import OUT, WORK

JOBS = [("scratch",SEED,STEPS),("flat",SEED,STEPS),("scratch2",SEED+1,STEPS),("scratch3",SEED+2,STEPS),
        ("extra",SEED,16384),("distill",SEED,16384)]


def route_logits(model,x,addr):
    h=model.hidden(x).flatten(0,1)
    root=model.root_scores(h).float()
    tail=addr>=COMMON
    _,groups,slots=model.routes(addr[tail])
    query=h[tail] @ model.proj.weight
    local=(model.code[groups] @ query.unsqueeze(-1)).squeeze(-1)+F.linear(query,model.slot)+model.local_bias[groups]
    return root,local.float(),slots


def distilled(student,teacher,x,y):
    addr=student.address[y].flatten()
    roots,_,_=student.routes(addr)
    r,l,slots=route_logits(student,x,addr)
    with torch.no_grad():
        tr,tl,_=route_logits(teacher,x,addr)
    loss=F.cross_entropy(r,roots,reduction="sum")+F.cross_entropy(l,slots,reduction="sum")
    soft=-(tr.softmax(-1)*r.log_softmax(-1)).sum()-(tl.softmax(-1)*l.log_softmax(-1)).sum()
    return (loss+soft)/(2*addr.numel())


def fit(name,seed,steps,raw,codec,layout,dv,pins):
    book=OUT/(name+"-fit.json")
    folder=WORK/name
    if book.exists():
        saved=json.loads(book.read_text())
        assert saved["pins"]==pins and all(checksum(folder/k)==v for k,v in saved["release"]["files"].items())
        return
    start_time=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    mode="tenfold-flat" if name=="flat" else "tenfold"
    torch.manual_seed(seed)
    model=TenfoldLM(layout,mode).cuda()
    count=sum(p.numel() for p in model.parameters())
    assert count<=1054307
    extra=name in ("extra","distill")
    if extra:
        model.load_state_dict(load_file(str(WORK/"scratch/story.safetensors")))
    teacher=None
    if name=="distill":
        teacher,_=load(ROOT/"final-radial")
        teacher=teacher.cuda().requires_grad_(False)
    optim=torch.optim.AdamW(model.parameters(),lr=.0006,betas=(.9,.95),fused=True)
    saved=WORK/(name+"-resume.pt")
    start=0
    gpu=elapsed=0.
    curve=[]
    if saved.exists():
        ck=torch.load(saved,map_location="cpu",weights_only=True)
        assert ck["pins"]==pins
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        start,curve,gpu,elapsed=(ck[k] for k in ("step","curve","gpu","elapsed"))
        del ck
    if start==0:
        curve.append(dict(step=0,nats=development(model,dv)))
    blocks=(len(raw)-1)//CONTEXT
    previous=None
    first,last=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    for step in range(start+1,steps+1):
        full_step=STEPS+step if extra else step
        epoch,j=divmod(full_step-1,blocks//BATCH)
        if epoch!=previous:
            order=np.random.default_rng(SEED+epoch).permutation(blocks)
            previous=epoch
        starts=order[j*BATCH:(j+1)*BATCH]*CONTEXT
        batch=torch.tensor(np.asarray(raw[starts[:,None]+np.arange(CONTEXT+1)],dtype=np.int64),device="cuda")
        first.record()
        peak=.0002 if extra else .0006
        optim.param_groups[0]["lr"]=peak*min(step/400,1.)*(.1+.9*(1+math.cos(math.pi*max(0,step-400)/(steps-400)))/2)
        optim.zero_grad(set_to_none=True)
        x,y=batch[:,:-1],batch[:,1:]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model.losses(x,y).mean() if teacher is None else distilled(model,teacher,x,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        last.record()
        last.synchronize()
        gpu+=first.elapsed_time(last)/1000
        if step%1024==0:
            nats=development(model,dv)
            seconds=elapsed+time.monotonic()-start_time
            curve.append(dict(step=step,nats=nats,seconds=seconds))
            if seconds<=1200 and not extra:
                release(model,WORK/(name+"-20min"),ROOT/"codec.json",step)
            state=dict(pins=pins,model=model.state_dict(),optim=optim.state_dict(),step=step,curve=curve,gpu=gpu,elapsed=seconds)
            torch.save(state,saved.with_suffix(".tmp"))
            os.replace(saved.with_suffix(".tmp"),saved)
            write(WORK/"progress.json",dict(job=name,step=step,total=steps,seconds=seconds,nats=nats))
            print(name,step,round(seconds,2),nats,flush=True)
    release(model,folder,ROOT/"codec.json",steps)
    manifest=json.loads((folder/"release.json").read_text())
    write(book,dict(name=name,seed=seed,steps=steps,targets=steps*BATCH*CONTEXT,parameters=count,release=manifest,
          seconds=elapsed+time.monotonic()-start_time,gpu_seconds=gpu,peak=torch.cuda.max_memory_allocated(),
          device=torch.cuda.get_device_name(),pins=pins,curve=curve))
    del model,optim,teacher
    torch.cuda.empty_cache()


def main():
    assert torch.cuda.device_count()==1
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    spec=json.loads(Path("evidence/extended/corpus.json").read_text())
    assert checksum(ROOT/"train.u16")==spec["train_sha256"] and checksum(ROOT/"codec.json")==spec["codec_sha256"]
    names=["radial/tenfold.py","radial/story_common.py","radial/block.py","research/tenfold/train.py",
           "research/tenfold/protocol.md","evidence/tenfold/reservation.json","evidence/extended/corpus.json",
           "docs/model/release.json","research/story/train.py"]
    pins={n:checksum(Path(n)) for n in names}
    cfg=json.loads((ROOT/"codec.json").read_text())
    codec=Codec(cfg["words"])
    dev=json.loads((ROOT/"dev.json").read_text())
    assert [key(r["text"]) for r in dev]==spec["panels"]["dev"]
    seq=np.asarray([t for r in dev for t in [BOUNDARY,*codec.encode(r["text"])]])
    dv=torch.tensor(seq[:len(seq)//257*257].reshape(-1,257),device="cuda")
    raw=np.memmap(ROOT/"train.u16",dtype="<u2",mode="r")
    for name,seed,steps in JOBS:
        fit(name,seed,steps,raw,codec,cfg["layout"],dv,pins)
    candidates={k:json.loads((OUT/(k+"-fit.json")).read_text())["curve"][-1]["nats"] for k in ("scratch","extra","distill")}
    winner=min(candidates,key=candidates.get)
    write(OUT/"selection.json",dict(development=candidates,selected=winner,
          checkpoints={k:checksum(WORK/k/"story.safetensors") for k,_,_ in JOBS}))


if __name__=="__main__":
    main()
