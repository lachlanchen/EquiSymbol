"""Train the optical line module with one or two consumer GPUs."""
from dataclasses import asdict
from pathlib import Path
import argparse
import math
import time

import cv2
import torch
from safetensors.torch import save_file

from radial.glyph_line import GlyphLine,LineConfig
from research.stream_legend import EVIDENCE,ROOT,read,write,sha
from research.stream_probe import Monitor
from research.stream_runtime import job,atomic_state
from research.stream_type import Typesetter

RUN=ROOT/"line"
N=48000
GLOBAL=192
WARM=4000


def schedule(i):
    frac = max(0.,(i-1600)/(N-1600))
    lr=.002*min(i/1600,.52+.48*math.cos(frac*math.pi))
    align=max(.03,min(1.,1.-(i-WARM)/3200)) if i<=38000 else 0.
    difficulty=min(1.,.2+i/11500)
    return lr,align,difficulty


def bindings():
    files = ["radial/glyph_line.py","radial/glyph_pixels.py","research/train_glyph_line.py",
             "research/stream_type.py","research/stream_probe.py","research/stream_runtime.py",
             "research/stream_legend.py","research/stream_line_data.py","research/stream_optical_panel.py",
             "evidence/stream-v1/image-plan.md","evidence/stream-v1/legend.json",
             "evidence/stream-v1/line-data.json","evidence/stream-v1/optical-panel.json"]
    return {p:sha(p) for p in files}


def warm_check(net,types,device):
    # A forward and backward equivalence check on actual fused GPU kernels, no retained update.
    from torch.nn import functional as F
    from radial.glyph_line import small_ctc
    x,y,n,_=types.draw(4,k=8,w=128)
    y[0,1]=y[0,0]
    y[1,4]=y[1,1]
    n.fill_(8)
    net.eval()
    feat=tuple(f.detach().requires_grad_() for f in net.optical_features(x))
    dense=net.dense(feat)
    full=F.ctc_loss(dense.transpose(0,1).contiguous(),y+1,torch.full_like(n,dense.size(1)),
                    n,reduction="none")
    sel=small_ctc(net.selected(feat,y),y,n)
    a=torch.autograd.grad(full.sum(),feat,retain_graph=True)
    b=torch.autograd.grad(sel.sum(),feat)
    values=float((full-sel).detach().abs().max())
    grad=max(float((u-v).abs().max()) for u,v in zip(a,b))
    if not (values<.002 and grad<.002):
        raise ValueError((values,grad))
    lab,prob,fallback=net.winners(feat)
    if not torch.equal(lab,dense.detach().argmax(-1)):
        raise ValueError("Top-symbol mismatch on warmup")
    net.train()
    return dict(n=4,max_nll_drift=values,max_grad_drift=grad,exhaustive_frames=fallback)


def fit(run):
    if (RUN/"fit.json").exists():
        raise RuntimeError("This training run already finished")
    RUN.mkdir(exist_ok=True,parents=True)
    pins=bindings()
    if (RUN/"binding.json").exists() and read(RUN/"binding.json")!=pins:
        raise RuntimeError("Changed code or sources")
    if run.master:
        write(RUN/"binding.json",pins)
    cv2.setNumThreads(1)
    start=time.monotonic()
    torch.manual_seed(47551)
    types=Typesetter(run.device,verify=run.master)
    monitor=Monitor() if run.master else None
    net=GlyphLine().to(device=run.device,memory_format=torch.channels_last)
    check=run.objects(warm_check(net,types,run.device))
    if run.master:
        print("equivalence",check,"parameters",sum(p.numel() for p in net.parameters()),flush=True)
    torch.backends.cudnn.allow_tf32=True
    learner=run.distribute(net,broadcast_buffers=False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.02,betas=(.9,.99),fused=True)
    checkpoint=RUN/"resume.pt"
    old_wall=0.
    points=[]
    first=0
    local=GLOBAL//run.world
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if saved["world"]!=run.world or saved["pins"]!=pins:
            raise ValueError("Use the same source and world size when resuming")
        opt.load_state_dict(saved["optimizer"])
        net.load_state_dict(saved["net"])
        old_wall,points,first=saved["wall"],saved["points"],saved["step"]
        torch.cuda.set_rng_state(saved["random"][run.rank])
        del saved
    else:
        torch.cuda.manual_seed(198316+run.rank)
    base=first
    run.barrier()
    torch.cuda.reset_peak_memory_stats()
    timer=time.monotonic()
    stats=torch.zeros(3,device=run.device,dtype=torch.float64)
    for i in range(first+1,N+1):
        lr,align,hard=schedule(i)
        batch=types.draw(local,strength=hard)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=learner(*batch,alignment=align)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        stats += torch.stack((loss.detach(),norm,batch[2].sum()))
        if i in (32,128) or i%400==0:
            torch.cuda.synchronize()
            elapsed=time.monotonic()-timer
            amount=(i-base)*run.world
            score,grad,characters=run.sum(stats).tolist()
            if not math.isfinite(score+grad):
                raise RuntimeError("Non-finite line loss")
            entry=dict(step=i,lr=lr,alignment=align,noise=hard,loss=score/amount,
                       gradient=grad/amount,seconds=elapsed,characters=int(characters),
                       lines=(i-base)*GLOBAL)
            if run.master:
                print("train",i,round(score/amount,4),round(grad/amount,3),
                      "chars/s",round(characters/elapsed),flush=True)
            # Average the final running-statistics buffers. No synchronized BN collectives per step.
            if i%4000==0 or i in (800,2000,5600):
                if run.world>1:
                    for v in net.buffers():
                        if v.is_floating_point():
                            run.sum(v).div_(run.world)
                if run.master:
                    entry["diagnostic"]=monitor(net,types.legend)
                    print("dev",i,{k:(v["exact"],round(v["cer"],4)) for k,v in entry["diagnostic"].items()},flush=True)
            if run.master:
                points.append(entry)
                write(RUN/"progress.json",points)
            if i%4000==0:
                random=run.objects(torch.cuda.get_rng_state())
                if run.master:
                    atomic_state(checkpoint,dict(step=i,net=net.state_dict(),optimizer=opt.state_dict(),
                        world=run.world,points=points,pins=pins,random=random,wall=old_wall+time.monotonic()-start))
            run.barrier()
            stats.zero_()
            base,timer=i,time.monotonic()
    usage=run.usage()
    if run.master:
        out=RUN/"model.safetensors"
        save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(out))
        total=sum(p["lines"] for p in points)
        assert total==N*GLOBAL
        info=dict(bindings=pins,config=asdict(net.cfg),global_batch=GLOBAL,devices=usage,
                  line_exposures=total,steps=N,preflight=check,
                  character_exposures=sum(p["characters"] for p in points),points=points,
                  active_seconds=sum(p["seconds"] for p in points),
                  wall_seconds=old_wall+time.monotonic()-start,weights=sha(out),
                  parameters=sum(p.numel() for p in net.parameters()))
        write(RUN/"fit.json",info)
        write(EVIDENCE/"line-fit.json",info)
        print("closed",info["weights"],info["character_exposures"],usage,flush=True)
    run.barrier()


if __name__=="__main__":
    with job() as owner:
        fit(owner)
