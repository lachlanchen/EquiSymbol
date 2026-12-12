"""Train the layout stem without any transcriptions or externally generated proposals."""
from pathlib import Path
import time
import math

import cv2
import torch
from safetensors.torch import save_file
from radial.glyph_layout import Bands,locate
from radial.glyph_pixels import ink_field
from research.stream_layout_data import pages
from research.stream_type import Typesetter
from research.stream_legend import ROOT,EVIDENCE,read,sha,write
from research.stream_probe import sources
from research.stream_runtime import job,atomic_state

RUN=ROOT/"layout"
N=16000
B=16


def train(owner):
    if (RUN/"fit.json").exists():
        raise FileExistsError("Completed")
    RUN.mkdir(parents=True,exist_ok=True)
    if owner.world!=1:
        raise ValueError("This small comparison uses one GPU")
    cv2.setNumThreads(1)
    pins={s:sha(s) for s in ["research/train_glyph_layout.py","research/stream_layout_data.py",
        "research/stream_type.py","radial/glyph_layout.py","radial/glyph_line.py","radial/glyph_pixels.py",
        "research/stream_runtime.py","evidence/stream-v1/optical-panel.json","evidence/stream-v1/line-data.json"]}
    clock=time.monotonic()
    types=Typesetter(owner.device)
    torch.manual_seed(909327)
    net=Bands().to(device=owner.device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    probes=[(r["group"],ink_field(pic),1+r["label"].count("\n")) for r,pic in sources("dev")
            if r["group"] in ("page-en","page-zh","digits")]
    steps=[]
    first=0
    old=0.
    backup=RUN/"resume.pt"
    if backup.exists():
        state=torch.load(backup,map_location="cpu",weights_only=True)
        assert state["pins"]==pins
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        steps,first,old=state["steps"],state["first"],state["old"]
        torch.cuda.set_rng_state(state["rng"])
    torch.cuda.reset_peak_memory_stats()
    values=torch.zeros(2,device=owner.device)
    begin=time.monotonic()
    last=first
    for i in range(first+1,N+1):
        lr=.002*min(i/400,.52+.48*math.cos(max(0,i-400)*math.pi/(N-400)))
        opt.param_groups[0]["lr"]=lr
        x,y=pages(types,b=B,strength=min(1.,.4+i/3200))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=net(x.contiguous(memory_format=torch.channels_last))
            loss=net.loss(pred,y)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
        opt.step()
        values+=torch.stack((loss.detach(),norm))
        if i in (32,160) or i%400==0:
            loss_value,g=(values/(i-last)).tolist()
            if not math.isfinite(loss_value+g):
                raise RuntimeError("Non-finite layout training")
            point=dict(step=i,loss=loss_value,grad=g,seconds=time.monotonic()-begin)
            if i%2000==0 or i==400:
                counts={}
                net.eval()
                for group,ink,lines in probes:
                    k=len(locate(net,ink,owner.device))
                    pair=counts.setdefault(group,[0,0])
                    pair[0]+=int(k==lines)
                    pair[1]+=1
                net.train()
                point["dev_line_counts"]=counts
            steps.append(point)
            print(point,flush=True)
            write(RUN/"progress.json",steps)
            if i%4000==0:
                atomic_state(backup,dict(net=net.state_dict(),opt=opt.state_dict(),steps=steps,pins=pins,
                    first=i,old=old+time.monotonic()-clock,rng=torch.cuda.get_rng_state()))
            values.zero_()
            last,begin=i,time.monotonic()
    out=RUN/"model.safetensors"
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(out))
    record=dict(bindings=pins,step=N,batch=B,pages=N*B,parameters=sum(p.numel() for p in net.parameters()),
                seconds=old+time.monotonic()-clock,weights=sha(out),devices=owner.usage(),steps=steps)
    write(RUN/"fit.json",record)
    write(EVIDENCE/"layout-fit.json",record)
    print("closed",record["weights"],record["devices"],flush=True)


if __name__=="__main__":
    with job(fraction=.45) as owner:
        train(owner)
