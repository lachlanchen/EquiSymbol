"""Continue all weights of the selected native model on every retained parallel sentence."""
from collections import Counter
import fcntl
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from radial.native_chat import restore
from research.native_glyph_data import Sources
from research.native_parallel_data import PUBLIC, RUN, WORK, read, sha, write
from research.train_native_copy import Packed, chosen_parent
from research.train_native_dialogue import Conversations
from research.train_native_glyph import device_batch
from research.vision_paths import gpu_lock

SEED, BATCH = 612128, 48
halt=False


def parent_folder():
    decision=read(RUN/"source-copy/selection.json")
    parent,weights=chosen_parent()
    if decision["parent"]!=weights:
        raise ValueError("Reading predecessor differs")
    return (RUN/"source-copy/terminal",decision["weights"]) if decision["qualified"] else (parent,weights)


class Pairs:
    def __init__(self):
        self.index=np.load(WORK/"index.npy",mmap_mode="r")
        self.tokens=np.memmap(WORK/"pairs.u16",mode="r",dtype="<u2")
        rng=np.random.default_rng(SEED)
        self.orders={s:rng.permutation(len(self.index)) for s in ("en","zh")}
        self.batches=math.ceil(len(self.index)/BATCH)

    def batch(self,lang,j):
        indices=self.orders[lang][j*BATCH:(j+1)*BATCH]
        samples=[]
        for i in indices:
            off,pz,nz,pe,ne=map(int,self.index[i])
            if lang=="en":
                off,p,n=off+pz+nz,pe,ne
            else:
                p,n=pz,nz
            words=torch.from_numpy(self.tokens[off:off+p+n].astype(np.int64))
            samples.append((words,p))
        width=max(len(s)-1 for s,_ in samples)
        x=torch.zeros((len(samples),width),dtype=torch.long)
        y=torch.full_like(x,-100)
        for i,(s,p) in enumerate(samples):
            x[i,:len(s)-1]=s[:-1]
            y[i,p-1:len(s)-1]=s[p:]
        return (x,y,None),len(samples)


def schedule(batches):
    # The last partial group still includes both directions and its two replay steps.
    for start in range(0,batches,2):
        for j in range(start,min(batches,start+2)):
            for lang in ("en","zh"):
                yield lang,j
        yield "replay",start
        yield "replay",start+1


def train():
    folder,parent=parent_folder()
    prep=read(PUBLIC/"data.json")
    if any(sha(WORK/name)!=v for name,v in prep["files"].items()) or sha(folder/"model.safetensors")!=parent:
        raise ValueError("Source or predecessor changed")
    if (WORK/"fit.json").is_file():
        original=read(WORK/"fit.json")
        if original["parent"]!=parent or sha(WORK/"terminal/model.safetensors")!=original["weights"]:
            raise ValueError("Completed parallel state differs")
        return
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    model,tok,parent_info=restore(folder)
    model.train().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00012,betas=(.9,.95),weight_decay=.05,fused=True)
    pairs=Pairs()
    previous=Sources(tok)
    human=Conversations("train")
    reader=Packed(RUN/"source-copy")
    plan=list(schedule(pairs.batches))
    binding={str(p):sha(p) for p in (PUBLIC/"data.json",PUBLIC/"protocol.md",PUBLIC/"general-retention.md",Path(__file__),Path("research/native_parallel_data.py"),
        Path("radial/native_glyph.py"),Path("radial/block.py"),Path("radial/native_copy.py"),RUN/"source-copy/selection.json")}
    resumed=WORK/"optimizer.pt"
    step=targets=0
    exposures=Counter(); previous_seconds=0.
    if resumed.exists():
        obj=torch.load(resumed,map_location="cpu",weights_only=True)
        if obj["binding"]!=binding or obj["parent"]!=parent:
            raise ValueError("Resume state differs")
        model.load_state_dict(obj["state"]);opt.load_state_dict(obj["opt"])
        step,targets,previous_seconds=obj["step"],obj["targets"],obj["seconds"]
        exposures.update(obj["exposures"]);del obj
    start=time.monotonic()
    def seconds():
        return previous_seconds+time.monotonic()-start
    def checkpoint():
        temp=WORK/"optimizer.partial"
        torch.save(dict(step=step,targets=targets,exposures=dict(exposures),seconds=seconds(),parent=parent,
                        binding=binding,state=model.state_dict(),opt=opt.state_dict()),temp)
        temp.replace(resumed)
    write(WORK/"owner.json",dict(pid=os.getpid(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],max_steps=len(plan),
                                 parent=parent,pairs=len(pairs.index),binding=binding))
    while step<len(plan) and not halt:
        domain,j=plan[step]
        step+=1
        if domain!="replay":
            batch,n=pairs.batch(domain,j)
        else:
            rng=np.random.default_rng(SEED+step)
            branch=j%4
            if branch==0:
                domain=sorted(human.domains)[(j//4)%len(human.domains)]
                pool=human.domains[domain]
                batch=human.tensors([pool[i] for i in rng.integers(len(pool),size=16)])
            elif branch==1:
                lang=("en","zh")[(j//4)%2]
                x,y=reader.batch(lang,rng)
                batch=(x,y,None);domain="reading_"+lang
            elif branch==2:
                batch,domain=previous.lm(((j+42000)*10)+1),"pretraining"
            else:
                # Cycle all four pictured domains, with numeric transcription every fifth pictured batch.
                k=j//4
                base_cycle=40000+k-k//5
                batch,domain=previous.batch(10*base_cycle+(10 if k%5==4 else 8))
            n=len(batch[0])
        exposures[domain]+=n
        x,y,pic=device_batch(*batch)
        lr=.00012*min(1,step/300)*(.1+.9*(1+math.cos(math.pi*step/len(plan)))/2)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            nll,ink=model.loss(x,y,pic)
        (nll+.12*ink).backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        targets+=int((y>=0).sum())
        if step%100==0:
            write(WORK/"progress.json",dict(step=step,max_steps=len(plan),targets=targets,exposures=dict(exposures),
                  seconds=seconds(),domain=domain,nll=float(nll.detach()),grad=float(grad),lr=lr,peak_cuda=torch.cuda.max_memory_allocated()))
        if step%500==0:
            checkpoint()
    checkpoint()
    if step!=len(plan):
        return
    if exposures["en"]!=len(pairs.index) or exposures["zh"]!=len(pairs.index):
        raise ValueError("A sentence was missed in the bilingual schedule")
    out=WORK/"terminal";out.mkdir(exist_ok=True)
    state={k:v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous() for k,v in model.state_dict().items()}
    cumulative=parent_info["step"]+step
    tmp=out/"model.next"
    save_file(state,str(tmp),metadata={"step":str(cumulative),"model":"EquiSymbol Native Glyph LM","initialization":"random"})
    tmp.replace(out/"model.safetensors")
    w=sha(out/"model.safetensors")
    write(out/"release.json",dict(step=cumulative,weights=w,parent=parent,targets=parent_info["targets"]+targets,
                                 source_copy_rank=parent_info.get("source_copy_rank")))
    write(WORK/"fit.json",dict(parent=parent,weights=w,step=step,targets=targets,exposures=dict(exposures),
          parameters=sum(p.numel() for p in model.parameters()),binding=binding,seconds=seconds(),device=torch.cuda.get_device_name(),
          peak_cuda=torch.cuda.max_memory_allocated()))
    print("Both translations of",len(pairs.index),"pairs trained",w,flush=True)


def stop(*_):
    global halt
    halt=True


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    index=int(os.environ["EQUISYMBOL_TRAIN_GPU"])
    with gpu_lock().with_name(f"ilm_gpu{index}.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train()
