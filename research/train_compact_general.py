"""Train or resume the complete compact dialogue pass on one CUDA device."""

from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from safetensors.torch import save_file

from radial.compact_general import CompactGeneral, PARENT, RELEASE, FONT
from research.chat_assets import checksum
from research.general_chat_data import write

W=Path(".local/compact-general")
E=Path("evidence/compact-general")


class Corpus:
    def __init__(self,split):
        self.index=json.loads((W/(split+".json")).read_text())
        self.data=np.memmap(W/(split+".i32"),mode="r",dtype="<i4")

    def batches(self):
        for start in range(0,len(self.index),512):
            group=sorted(self.index[start:start+512],key=lambda r:r[1]+r[2])
            batch=[]
            for r in group:
                if batch and (len(batch)>=32 or (len(batch)+1)*(r[1]+r[2])>4096):
                    yield batch
                    batch=[]
                batch.append(r)
            if batch:yield batch

    def tensors(self,rows):
        width=max(r[1]+r[2]-1 for r in rows)
        x=np.zeros((len(rows),width),np.int64)
        y=np.full_like(x,-100)
        for i,(pos,n,k,_,_) in enumerate(rows):
            seq=self.data[pos:pos+n+k]
            x[i,:n+k-1]=seq[:-1]
            y[i,n-1:n+k-1]=seq[n:]
        return torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda()


@torch.no_grad()
def evaluate(model,corpus,visual=True):
    sums=defaultdict(lambda:[0.,0])
    groups=defaultdict(lambda:[0.,0])
    for rows in corpus.batches():
        x,y=corpus.tensors(rows)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            losses=model.losses(x,y,visual).double().cpu()
        n=0
        for _,_,k,source,g in rows:
            bits=float(losses[n:n+k].sum())/math.log(2)
            for obj in (sums[source],groups[source+"/"+g]):
                obj[0]+=bits;obj[1]+=k
            n+=k
    return dict(bits_per_token={s:v[0]/v[1] for s,v in sums.items()},groups=dict(groups))


def save_release(model,folder,step,phase):
    folder.mkdir(parents=True,exist_ok=True)
    for f in ["tokenizer.json","tokenizer_config.json","LICENSE.upstream","NOTICE.txt"]:
        shutil.copyfile(PARENT/f,folder/f)
    state={k:(v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k,v in model.state_dict().items()}
    weights=folder/"model.safetensors"
    save_file(state,str(weights)+".tmp")
    Path(str(weights)+".tmp").replace(weights)
    write(folder/"release.json",dict(step=step,phase=phase,parameters=sum(v.numel() for v in model.parameters()),
         font_sha256=checksum(FONT),parent=checksum(PARENT/"model.safetensors"),files={p.name:checksum(p) for p in folder.iterdir()
             if p.name in ("model.safetensors","tokenizer.json","tokenizer_config.json","LICENSE.upstream","NOTICE.txt")}))


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Exactly one visible GPU required")
    torch.set_num_threads(2)
    torch.manual_seed(20261211)
    meta=json.loads((E/"data.json").read_text())
    for f,d in meta["files"].items():
        if checksum(W/f)!=d:raise ValueError(f)
    data=Corpus("train");dev=Corpus("dev")
    batches=list(data.batches()); total=len(batches)
    milestones={math.ceil(total*j/100) for j in (75,80,85,90,95,100)}
    model,tok=CompactGeneral.initial()
    model.cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=4e-5,weight_decay=.01,fused=True)
    binding=dict(data=checksum(E/"data.json"),parent=checksum(PARENT/"model.safetensors"),
                 implementation=checksum(Path("radial/compact_general.py")),trainer=checksum(Path(__file__)))
    resume=W/"state.pt"
    avg={}; samples=0;targets=0; step=0;seconds=0.
    if resume.is_file():
        snap=torch.load(resume,map_location="cpu",weights_only=True)
        if snap["binding"]!=binding:raise ValueError("Resume bindings differ")
        model.load_state_dict(snap["model"]);opt.load_state_dict(snap["opt"])
        avg=snap["avg"];samples=snap["samples"];targets=snap["targets"];step=snap["step"];seconds=snap["seconds"]
        del snap
    else:
        write(E/"baseline-dev.json",evaluate(model,dev))
    start=time.monotonic()
    def elapsed():return seconds+time.monotonic()-start
    def snapshot(i):
        path=resume.with_suffix(".tmp")
        torch.save(dict(binding=binding,model=model.state_dict(),opt=opt.state_dict(),avg=avg,
                        samples=samples,targets=targets,step=i,seconds=elapsed()),path)
        path.replace(resume)
    print(json.dumps(dict(device=torch.cuda.get_device_name(),steps=total,rows=len(data.index),start_step=step,
                          params=sum(p.numel() for p in model.parameters()),milestones=sorted(milestones))),flush=True)
    for i in range(step+1,total+1):
        rows=batches[i-1];x,y=data.tensors(rows)
        opt.param_groups[0]["lr"]=4e-5*min(i/100.,1.)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model.losses(x,y).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        targets+=sum(r[2] for r in rows)
        if i in milestones:
            samples+=1
            for k,v in model.named_parameters():
                p=v.detach().cpu()
                if k in avg:avg[k].add_(p)
                else:avg[k]=p.clone()
        if i%100==0 or i in (1,10,total):
            stats=dict(step=i,total=total,targets=targets,loss=float(loss),grad_norm=float(norm),
                       seconds=elapsed(),peak_allocated=torch.cuda.max_memory_allocated())
            print(json.dumps(stats),flush=True)
            with (W/"progress.jsonl").open("a") as f:f.write(json.dumps(stats)+"\n")
        if i%250==0 or i in milestones or i==32:
            snapshot(i)
        if i in (32,512,2048):
            save_release(model,W/"preview",i,"unqualified training preview")
        if i in (512,2048):
            write(E/f"dev-{i}.json",evaluate(model,dev))
    assert samples==6
    write(E/"last-dev.json",evaluate(model,dev))
    with torch.no_grad():
        for k,v in model.named_parameters():v.copy_(avg[k]/samples)
    save_release(model,RELEASE,total,"six-checkpoint mean")
    restored,_=CompactGeneral.load(RELEASE);restored.cuda()
    test=Corpus("test");base,_=CompactGeneral.initial();base.cuda()
    for name,net,visual in [("initial",base,True),("average",restored,True),("average-without-ink",restored,False)]:
        write(E/(name+"-test.json"),evaluate(net,test,visual))
    write(E/"run.json",dict(binding=binding,steps=total,targets=targets,rows=len(data.index),snapshots=sorted(milestones),
                             seconds=elapsed(),gpu=torch.cuda.get_device_name(),peak_allocated=torch.cuda.max_memory_allocated(),
                             release=checksum(RELEASE/"release.json")))


if __name__=="__main__":main()
