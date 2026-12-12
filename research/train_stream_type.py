"""Adapt a single optical transducer to intact, mixed-script sequences."""
import math
from pathlib import Path
import time
import cv2
import numpy as np
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from radial.glyph_line import GlyphLine
from research.stream_legend import ROOT,EVIDENCE,read,write,sha
from research.stream_runtime import job,atomic_state
from research.stream_reprint import DIR,K,H,W,N
from research.stream_type import Typesetter
from research.stream_probe import Monitor

TARGET=ROOT/"continued"
STEPS,BATCH=12000,128


class Prints:
    def __init__(self,device):
        meta=read(EVIDENCE/"type-data.json")
        assert meta["n"]==N and all(sha(DIR/file)==pin for file,pin in meta["files"].items())
        self.images=torch.from_numpy(np.fromfile(DIR/"pixels.bin",np.uint8)).view(N,1,H,W).to(device)
        self.labels=torch.from_numpy(np.load(DIR/"labels.npy").astype("int64")).to(device)
        self.device=device

    def next(self,b):
        row=torch.randint(N,(b,),device=self.device)
        data=self.images[row].float()/255.
        targets=self.labels[row]
        width=targets[:,0,None,None].float()
        def u(lo,hi):
            return torch.rand((b,1,1),device=self.device)*(hi-lo)+lo
        # A continuous similarity change, then subpixel baseline and sampling errors.
        sx=torch.minimum((W-3)/width,u(.82,1.22))
        sy=u(.81,1.15)
        left=u(0.,1.)*torch.minimum(torch.full_like(width,18.),W-width*sx)
        x=torch.arange(W,device=self.device)[None,None,:]+.5-left
        y=torch.arange(H,device=self.device)[None,:,None]-15.5
        tx=(x+y*u(-.08,.08))/sx
        ty=(y-u(-1.4,1.4)+(x-width*sx*.5)*u(-.009,.009))/sy
        grid=torch.stack((tx*(2/W)-1,ty*(2/H)),dim=-1)
        src=F.grid_sample(data,grid,mode="bilinear",align_corners=False)
        src=src+(F.avg_pool2d(src,3,1,1)-src)*u(-.3,.85)[:,None]
        low=F.interpolate(F.avg_pool2d(src,2),size=(H,W),mode="bilinear",align_corners=False)
        src=src+(low-src)*u(-1.6,.80)[:,None].clamp_min(0)
        thick=F.max_pool2d(src,3,1,1)
        src=src+(thick-src)*u(-.3,.48)[:,None]
        src=src*u(.70,1.25)[:,None]+u(-.1,.12)[:,None]+torch.randn_like(src)*u(0.,.07)[:,None]
        return src.clamp(0.,1.).contiguous(memory_format=torch.channels_last),targets[:,2:],targets[:,1]


def train(run):
    TARGET.mkdir(exist_ok=True)
    if (TARGET/"fit.json").exists():
        raise FileExistsError("Already finished")
    files=["research/train_stream_type.py","research/stream_reprint.py","research/stream_type.py",
           "research/stream_runtime.py","research/stream_probe.py","radial/glyph_line.py",
           "radial/glyph_pixels.py","evidence/stream-v1/line-fit.json",
           "evidence/stream-v1/type-data.json","evidence/stream-v1/typography-plan.md"]
    pins={name:sha(name) for name in files}
    for name,pin in read(EVIDENCE/"line-fit.json")["bindings"].items():
        if sha(name)!=pin:
            raise ValueError(name)
    weights=ROOT/"line/model.safetensors"
    if sha(weights)!=read(EVIDENCE/"line-fit.json")["weights"]:
        raise ValueError(weights)
    start=time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(884697)
    module=GlyphLine()
    module.load_state_dict(load_file(str(weights)))
    module=module.to(device=run.device,memory_format=torch.channels_last)
    primary=Typesetter(run.device,verify=run.master)
    secondary=Prints(run.device)
    monitor=Monitor() if run.master else None
    model=run.distribute(module,broadcast_buffers=False)
    opt=torch.optim.AdamW(module.parameters(),lr=.0001,fused=True,betas=(.9,.99),weight_decay=.02)
    backup=TARGET/"last.pt"
    records=[]
    first=0
    previous=0.
    if backup.exists():
        state=torch.load(backup,map_location="cpu",weights_only=True)
        assert state["world"]==run.world and state["pins"]==pins
        module.load_state_dict(state["module"])
        opt.load_state_dict(state["optimizer"])
        records,first,previous=state["records"],state["step"],state["elapsed"]
        torch.cuda.set_rng_state(state["rng"][run.rank])
        del state
    else:
        torch.cuda.manual_seed(8134771+run.rank)
    run.barrier()
    b=BATCH//run.world
    timer=time.monotonic()
    values=torch.zeros(4,device=run.device,dtype=torch.float64)
    torch.cuda.reset_peak_memory_stats()
    base=first
    for i in range(first+1,STEPS+1):
        rate=.00036*min(.16+i/400,.56+.44*math.cos(max(0,i-400)*math.pi/(STEPS-400)))
        opt.param_groups[0]["lr"]=rate
        second=i%3!=0
        pixels,labels,n=secondary.next(b) if second else primary.draw(b)[:3]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model(pixels,labels,n)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(module.parameters(),2.)
        opt.step()
        values+=torch.stack([loss.detach(),norm,n.sum(),n.sum()*int(second)])
        if i in (32,128) or i%400==0:
            lossval,g,characters,sub=run.sum(values).tolist()
            elapsed=time.monotonic()-timer
            if not math.isfinite(lossval+g):
                raise ValueError("Diverged")
            rec=dict(step=i,loss=lossval/((i-base)*run.world),grad=g/((i-base)*run.world),lr=rate,
                     chars=int(characters),unbroken=int(sub),time=elapsed)
            if i%2000==0 or i==400:
                for buf in module.buffers():
                    if buf.is_floating_point():
                        run.sum(buf).div_(run.world)
                if run.master:
                    rec["dev"]=monitor(module,primary.legend)
                    print({k:(d["exact"],round(d["cer"],4)) for k,d in rec["dev"].items()},flush=True)
            if run.master:
                records.append(rec)
                print(i,round(rec["loss"],5),round(rec["grad"],5),int(characters/elapsed),flush=True)
                write(TARGET/"progress.json",records)
            if i%4000==0:
                rng=run.objects(torch.cuda.get_rng_state())
                if run.master:
                    atomic_state(backup,dict(module=module.state_dict(),optimizer=opt.state_dict(),
                        rng=rng,step=i,world=run.world,pins=pins,records=records,elapsed=previous+time.monotonic()-start))
            run.barrier()
            values.zero_()
            timer=time.monotonic()
            base=i
    usage=run.usage()
    if run.master:
        name=TARGET/"model.safetensors"
        save_file({k:v.detach().cpu().contiguous() for k,v in module.state_dict().items()},str(name))
        record=dict(pins=pins,devices=usage,weights=sha(name),parent=sha(weights),
                    steps=STEPS,global_batch=BATCH,examples=STEPS*BATCH,whole_lines=STEPS*BATCH*2//3,
                    records=records,glyphs=sum(r["chars"] for r in records),
                    parameters=sum(p.numel() for p in module.parameters()),elapsed=previous+time.monotonic()-start)
        write(TARGET/"fit.json",record)
        write(EVIDENCE/"type-fit.json",record)
        print("closed",record["weights"],usage,flush=True)
    run.barrier()


if __name__=="__main__":
    with job() as run:
        train(run)
