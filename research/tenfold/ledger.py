"""Matched fine-tuning and free, stopped inventory reading on one GPU."""
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from radial.story_runtime import load
from research.chat_assets import checksum
from research.extended.data import ROOT
from research.story.data import BOUNDARY, key
from research.story.evaluate import measure
from research.story.train import release, write
from research.tenfold.ledger_data import OUT, WORK, SEED, TASKS, cases, digest, families, pair

PARENTS = {"small":Path("docs/micro/model"), "large":Path("docs/model")}
STEPS = 8192


def bank(codec):
    rand = random.Random(SEED)
    train = families()[0]
    tokens = np.zeros((65536,128),dtype=np.uint16)
    spans = np.zeros((len(tokens),2),dtype=np.uint8)
    for i,row in enumerate(tokens):
        prompt, answer = rand.choice(pair(rand,rand.choice(train),rand.choice(TASKS),rand.randrange(3)))
        prefix = [BOUNDARY,*codec.encode(prompt)]
        response = codec.encode(" " + answer) + [BOUNDARY]
        seq = prefix + response
        assert len(seq)<=len(row)
        row[:len(seq)] = seq
        spans[i] = (len(prefix)-1,len(seq)-1)
    return tokens,spans


def fit(name):
    destination = WORK/name
    receipt = OUT/(name+"-fit.json")
    if receipt.exists():
        assert checksum(destination/"release.json")==json.loads(receipt.read_text())["release"]
        return
    torch.manual_seed(SEED)
    model,codec=load(PARENTS[name])
    model.cuda().train()
    tokens,spans=bank(codec)
    raw=np.memmap(ROOT/"train.u16",dtype="<u2",mode="r")
    rng=np.random.default_rng(SEED)
    optim=torch.optim.AdamW(model.parameters(),lr=.0003,betas=(.9,.95),fused=True)
    trace=[]
    start=time.monotonic()
    for step in range(1,STEPS+1):
        if step%5==0:
            index=rng.integers(0,len(raw)-129,size=32)
            batch=torch.as_tensor(raw[index[:,None]+np.arange(129)].astype("int64"),device="cuda")
            mask=None
        else:
            idx=rng.integers(len(tokens),size=32)
            low,high=spans[idx].T
            width=int(high.max())
            batch=torch.as_tensor(tokens[idx,:width+1].astype("int64"),device="cuda")
            pos=np.arange(width)
            mask=torch.as_tensor((pos>=low[:,None])&(pos<high[:,None]),device="cuda")
        optim.param_groups[0]["lr"]=.0003*min(step/200,1)*(.1+.9*(1+math.cos(math.pi*max(0,step-200)/(STEPS-200)))/2)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            costs=model.losses(batch[:,:-1],batch[:,1:]).reshape_as(batch[:,1:])
            loss=costs.mean() if mask is None else costs[mask].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        if step%1024==0:
            trace.append(dict(step=step,nats=float(loss),seconds=time.monotonic()-start))
            print(name,trace[-1],flush=True)
    release(model,destination,ROOT/"codec.json",STEPS)
    write(receipt,dict(release=checksum(destination/"release.json"),parent=checksum(PARENTS[name]/"release.json"),
          elapsed=time.monotonic()-start,trace=trace,reservation=checksum(OUT/"reservation.json"),
          unique_training_bank=len(tokens),record_exposures=32*(STEPS-STEPS//5),story_targets=32*128*(STEPS//5)))


@torch.inference_mode()
def free(model,codec,prompts):
    buckets=defaultdict(list)
    device=next(model.parameters()).device
    for i,p in enumerate(prompts):
        prefix=[BOUNDARY,*codec.encode(p)]
        buckets[len(prefix)].append((i,prefix))
    answers=[None]*len(prompts)
    for rows in buckets.values():
        for offset in range(0,len(rows),32):
            group=rows[offset:offset+32]
            seq=torch.tensor([v for _,v in group],device=device)
            steps=[]
            for _ in range(8):
                new=model.next_logp(seq).argmax(-1)
                steps.append(new)
                seq=torch.cat((seq,new[:,None]),1)
                if (torch.stack(steps)==BOUNDARY).any(0).all():break
            for (idx,_),out in zip(group,torch.stack(steps,1).tolist()):
                stop=BOUNDARY in out
                if stop:out=out[:out.index(BOUNDARY)]
                answers[idx]=dict(text=codec.decode(out),ids=out,stop="eos" if stop else "limit")
    return answers


def summarize(rows):
    levels={}
    for level in ("familiar","unseen"):
        relevant=[r for r in rows if r["level"]==level]
        counts={k:{t:sum(r[k] for r in relevant if r["task"]==t) for t in TASKS} for k in PARENTS}
        small,large=[np.asarray([r[k] for r in relevant],int).reshape(-1,3) for k in PARENTS]
        delta=(small-large).mean(1)
        draw=np.random.default_rng(SEED).choice(delta,size=(10000,128)).mean(1)
        ci=np.quantile(draw,[.025,.975]).tolist()
        levels[level]=dict(pairs=len(relevant),counts=counts,delta=float(delta.mean()),ci=ci,
                           passed=bool(min(small.mean(),large.mean())>=.90 and small.mean(0).min()>=.85 and ci[0]>=-.05))
    return levels


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    assert torch.cuda.device_count()==1
    reservation=json.loads((OUT/"reservation.json").read_text())
    assert all(checksum(Path(p))==h for p,h in reservation["sources"].items())
    for arm in PARENTS:fit(arm)
    write(OUT/"freeze.json",{k:checksum(WORK/k/"release.json") for k in PARENTS})
    panel=cases()
    assert digest(json.dumps(panel))==reservation["case_digest"]
    prompts=[p for r in panel for p,_ in r["records"]]
    texts=json.loads((WORK/"stories.json").read_text())
    assert [key(t) for t in texts]==reservation["story_ids"]
    sizes=sum(len(t.encode()) for t in texts)
    story={}
    for arm in PARENTS:
        for phase,folder in (("before",PARENTS[arm]),("after",WORK/arm)):
            model,codec=load(folder)
            model.cuda()
            bits=measure(model,codec.encode,codec.decode,BOUNDARY,texts)
            story[arm+"_"+phase]=sum(t["bits"] for t in bits)/sizes
            write(OUT/(arm+"-"+phase+"-stories.json"),bits)
            if phase=="after":
                write(OUT/(arm+"-answers.json"),free(model,codec,prompts))
            del model
    for arm in PARENTS:
        answers=json.loads((OUT/(arm+"-answers.json")).read_text())
        for i,r in enumerate(panel):
            r[arm]=all(a["stop"]=="eos" and a["text"].strip().casefold()==target.casefold()
                       for a,(_,target) in zip(answers[2*i:2*i+2],r["records"]))
    write(OUT/"pairs.json",panel)
    levels=summarize(panel)
    write(OUT/"result.json",dict(levels=levels,qualified=all(v["passed"] for v in levels.values()),
         fresh_story_bpb=story,fresh_story_bytes=sizes,device=torch.cuda.get_device_name(),
         records=len(prompts),families=128,freeze=checksum(OUT/"freeze.json"),pairs=checksum(OUT/"pairs.json")))
    print(levels,story,flush=True)


if __name__=="__main__":
    main()
