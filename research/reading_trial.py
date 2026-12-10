"""Train three output adaptations and score generated answers on one GPU."""
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.reading import ARMS, RELEASE, Reader, Residual
from research.chat_assets import CHECKPOINT,REVISION,WEIGHTS,checksum
from research.reading_data import roster,twins,grade,PINS
from research.sweep import write
from pathlib import Path
OUT=Path("evidence/reading")


def grouped_logmass(logits,groups):
    # Compute each group in log space, including extremely unlikely symbols.
    return torch.stack([logits[groups==i].logsumexp(0) for i in range(6)])


@torch.no_grad()
def features(net,rows):
    states=[]
    for row in rows:
        prompt,passage=net.prompt(row["passage"],row["question"])
        answer=net.tokenizer.encode(row["answers"][0],add_special_tokens=False)
        ids=torch.tensor([prompt+answer],device=net.device)
        hidden=net.net.model(ids,use_cache=False).last_hidden_state[0,len(prompt)-1:]
        scores=net.net.lm_head(hidden).float()
        for j,target in enumerate([*answer,net.end]):
            groups=passage.groups(answer[:j],net.size,net.stops,net.device)
            base=scores[j]
            states.append((hidden[j].clone(),torch.tensor(target,device=net.device),
                      grouped_logmass(base,groups),groups[target],grouped_logmass(base,net.fixed),net.fixed[target]))
    return tuple(torch.stack(column) for column in zip(*states))


def synchronized():
    torch.cuda.synchronize()
    return time.perf_counter()


def fit(net):
    RELEASE.mkdir(parents=True,exist_ok=True)
    rows=roster(net.tokenizer,"train")
    start=synchronized()
    hidden,targets,radial,rg,fixed,fg=features(net,rows)
    stats=dict(feature_seconds=synchronized()-start,rows=len(rows),positions=len(targets),ids=[r["id"] for r in rows],
          input_sha=PINS["train"],revision=REVISION,base_weights=WEIGHTS,files={},arms={})
    for mode in ("radial","fixed","lowrank"):
        torch.manual_seed(814)
        adapter=Residual(mode,net.width,net.size).to(net.device)
        optimizer=torch.optim.AdamW(adapter.parameters(),lr=.001)
        generator=torch.Generator().manual_seed(814)
        start=synchronized()
        loss_history=[]
        for epoch in range(3):
            total=0.
            for batch in torch.randperm(len(targets),generator=generator).split(32):
                x=hidden[batch]
                delta=adapter(x.float())
                if mode=="lowrank":
                    logits=net.net.lm_head(x).float()
                    loss=F.cross_entropy(logits+delta,targets[batch])
                else:
                    masses,labels=(radial,rg) if mode=="radial" else (fixed,fg)
                    loss=F.cross_entropy(masses[batch]+delta,labels[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                total+=float(loss.detach())*len(x)
            loss_history.append(total/len(targets))
        seconds=synchronized()-start
        path=RELEASE/(mode+".safetensors")
        save_file({k:v.cpu() for k,v in adapter.state_dict().items()},str(path))
        stats["files"][path.name]=checksum(path)
        stats["arms"][mode]=dict(parameters=sum(p.numel() for p in adapter.parameters()),seconds=seconds,
                    objective="full token" if mode=="lowrank" else "root group",loss=loss_history)
        print(mode,stats["arms"][mode],flush=True)
    stats.update(gpu=torch.cuda.get_device_name(),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                 base_parameters=sum(p.numel() for p in net.net.parameters()))
    write(RELEASE/"fit.json",stats)


def summary(rows,paired):
    output={}
    by=defaultdict(list)
    for i,r in enumerate(rows):by[r["title"]].append(i)
    groups=list(by.values())
    rng=np.random.default_rng(814)
    draws=rng.integers(0,len(groups),(10000,len(groups)))
    for mode in ARMS:
        a=np.array([r[mode]["grade"] for r in rows])
        item=dict(exact=float(a[:,0].mean()),f1=float(a[:,1].mean()),caps=sum(r[mode]["stop"]=="length" for r in rows))
        if paired:item["both"]=sum(bool(a[g,0].all()) for g in groups)
        else:
            item["vs"]={}
            for control in ARMS:
                b=np.array([r[control]["grade"] for r in rows])
                sums=np.array([(a[g]-b[g]).sum(axis=0) for g in groups])
                n=np.array([len(g) for g in groups])
                diff=sums[draws].sum(1)/n[draws].sum(1)[:,None]
                item["vs"][control]=np.quantile(diff,[.025,.975],axis=0).T.tolist()
        output[mode]=item
    return dict(questions=len(rows),groups=len(groups),arms=output)


def assess(net):
    OUT.mkdir(exist_ok=True,parents=True)
    net.restore(modes=ARMS)
    counterfactual=twins()
    for name,rows in [("squad",roster(net.tokenizer,"dev")),("english",counterfactual[:64]),("chinese",counterfactual[64:])]:
        outputs=[]
        for i,row in enumerate(rows):
            record={k:row[k] for k in ("id","title")}
            if name!="squad":record.update(row)
            for mode in ARMS:
                begin=synchronized()
                result=net.answer(row["passage"],row["question"],mode)
                result["seconds"]=synchronized()-begin
                result["grade"]=grade(result["text"],row["answers"])
                record[mode]=result
            outputs.append(record)
            if (i+1)%16==0:print(name,i+1,flush=True)
        write(OUT/(name+".json"),dict(fit_sha=checksum(RELEASE/"fit.json"),input_sha=PINS["dev"] if name=="squad" else checksum(Path("research/reading_data.py")),rows=outputs,summary=summary(outputs,name!="squad")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["fit","evaluate"])
    args=parser.parse_args()
    if torch.cuda.device_count()!=1:raise RuntimeError("One visible GPU required")
    if checksum(CHECKPOINT/"model.safetensors")!=WEIGHTS:raise ValueError("Base digest mismatch")
    torch.set_num_threads(2)
    net=Reader(device="cuda")
    (fit if args.stage=="fit" else assess)(net)
