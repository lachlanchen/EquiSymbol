"""Train input-address projections on the chosen native checkpoint, on one GPU."""
from collections import defaultdict
import fcntl
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from radial.native_copy import NativeCopyLM
from research.native_copy_data import PUBLIC, RUN, WORK, read, sha, write
from research.vision_paths import gpu_lock

STEPS, BATCH, SEED = 12000, 16, 612125
halt = False


class Packed:
    def __init__(self, directory):
        self.words=np.memmap(directory/"train.u16",dtype="<u2",mode="r")
        self.domains=defaultdict(list)
        for row in read(directory/"train.json"):
            self.domains[row[3]].append(row)

    def batch(self, name, rng):
        pool=self.domains[name]
        picks=[pool[i] for i in rng.integers(len(pool),size=BATCH)]
        width=max(r[1]+r[2]-1 for r in picks)
        x=torch.zeros((BATCH,width),dtype=torch.long)
        y=torch.full_like(x,-100)
        for i,(offset,p,n,*_) in enumerate(picks):
            s=torch.from_numpy(self.words[offset:offset+p+n].astype(np.int64))
            x[i,:p+n-1]=s[:-1]
            y[i,p-1:p+n-1]=s[p:]
        return x.cuda(),y.cuda()


def chosen_parent():
    choice=read(RUN/"dialogue/preferred.json")
    if choice["preferred"]=="candidate":
        return RUN/"dialogue/terminal",choice["candidate"]
    if choice["preferred"]=="base":
        return RUN/"terminal",choice["parent"]
    raise ValueError("Invalid parent decision")


def train():
    folder,parent=chosen_parent()
    source=read(PUBLIC/"data.json")
    if min(source["held"].get(l,0) for l in ("en","zh"))<12:
        raise ValueError("Insufficient clean held articles")
    if any(sha(WORK/k)!=v for k,v in source["files"].items()) or sha(folder/"model.safetensors")!=parent:
        raise ValueError("Source or checkpoint differs")
    if read(folder/"release.json")["weights"]!=parent:
        raise ValueError("Parent release differs")
    if (WORK/"fit.json").exists():
        if read(WORK/"fit.json")["parent"]!=parent or sha(WORK/"terminal/model.safetensors")!=read(WORK/"fit.json")["weights"]:
            raise ValueError("Completed reader is inconsistent")
        return
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=NativeCopyLM()
    missing,unexpected=model.load_state_dict(load_file(str(folder/"model.safetensors")),strict=False)
    if set(missing)!={f"copy_head.{k}" for k in model.copy_head.state_dict()} or unexpected:
        raise ValueError("Unexpected native checkpoint structure")
    model.requires_grad_(False).eval().cuda()
    head=model.copy_head.requires_grad_(True)
    opt=torch.optim.AdamW(head.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
    sources=Packed(WORK)
    human=Packed(RUN/"dialogue")
    binding={str(p):sha(p) for p in (PUBLIC/"data.json",PUBLIC/"protocol.md",Path(__file__),Path("radial/native_copy.py"),
            Path("radial/native_glyph.py"),Path("radial/block.py"),RUN/"dialogue/preferred.json")}
    fit=WORK/"optimizer.pt"
    step,targets,previous_time=0,0,0.
    if fit.exists():
        saved=torch.load(fit,map_location="cpu",weights_only=True)
        if saved["binding"]!=binding or saved["parent"]!=parent:
            raise ValueError("Cannot resume from different weights or source")
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["optimizer"])
        step,targets,previous_time=saved["step"],saved["targets"],saved["seconds"]
    start=time.monotonic()
    def save():
        tmp=fit.with_suffix(".next")
        torch.save(dict(binding=binding,parent=parent,step=step,targets=targets,seconds=previous_time+time.monotonic()-start,
                        head=head.state_dict(),optimizer=opt.state_dict()),tmp)
        tmp.replace(fit)
    while step<STEPS and not halt:
        step+=1
        lap,slot=divmod(step-1,10)
        rng=np.random.default_rng(SEED+step)
        if slot<8:
            domain=("en","zh")[slot%2]
            x,y=sources.batch(domain,rng)
        else:
            domain=("crosswoz","oasst_en","oasst_zh")[(2*lap+slot-8)%3]
            x,y=human.batch(domain,rng)
        lr=.001*min(1,step/200)*(.12+.88*(1+math.cos(math.pi*step/STEPS))/2)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            with torch.no_grad():
                h=model.hidden(x)
            nll=head.target_loss(model,h,x,y)
        nll.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        targets+=int((y>=0).sum())
        if step%100==0:
            write(WORK/"progress.json",dict(step=step,targets=targets,nll=float(nll.detach()),domain=domain))
        if step%500==0:
            save()
    save()
    if step<STEPS:
        return
    terminal=WORK/"terminal"
    terminal.mkdir(exist_ok=True)
    ancestor=read(folder/"release.json")
    cumulative=ancestor["step"]+step
    state={k:v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous() for k,v in model.state_dict().items()}
    tmp=terminal/"model.tmp"
    save_file(state,str(tmp),metadata=dict(step=str(cumulative),model="EquiSymbol Native Glyph LM",initialization="random"))
    tmp.replace(terminal/"model.safetensors")
    weight=sha(terminal/"model.safetensors")
    write(terminal/"release.json",dict(step=cumulative,weights=weight,source_copy_rank=head.rank,parent=parent,
                                      targets=ancestor["targets"]+targets,reader_updates=step))
    write(WORK/"fit.json",dict(parent=parent,weights=weight,binding=binding,step=step,targets=targets,
          trainable=sum(p.numel() for p in head.parameters()),total=sum(p.numel() for p in model.parameters()),
          gpu=torch.cuda.get_device_name(),peak_allocated=torch.cuda.max_memory_allocated(),
          seconds=previous_time+time.monotonic()-start))
    print("Complete source-copy fit",step,weight,flush=True)


def stop(*_):
    global halt
    halt=True


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    index=int(os.environ["EQUISYMBOL_TRAIN_GPU"])
    with gpu_lock().with_name(f"ilm_gpu{index}.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train()
