"""Fit pictured table queries and evaluate with autoregressive follow-up history."""
import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
import fcntl
import gc
import gzip
import json
import os
import re
import time

import numpy as np
import torch
from PIL import Image
from research.dialogue_stage import turn_example
from research.dialogue_stage_data import LOCAL
from research.public_qa_data import sha,write
from research.public_qa_run import CONTROLS,load
from research.public_qa_score import paired
from research.table_reasoning_data import ROOT,OUT
from research.vision_paths import gpu_lock
from radial.long_vision import LongVisionChat
from radial.vision_batch import Example,backward_group,subgroups

PARENT=CONTROLS/"human-dialogue.safetensors"
PARENT_SHA="9ddce29e98e949e15b5c1ed5f8f6b72da10633e531c1468a06cb5acd31efaaba"

def cohort(name):
    p=ROOT/(name+".json")
    if sha(p)!=json.loads((OUT/"data.json").read_bytes())["cohorts"][name]:raise ValueError(name)
    return json.loads(p.read_bytes())

def turns(q,first=None,reply=None):
    user=lambda s,im:dict(role="user",content=([{"type":"image"}] if im else [])+[{"type":"text","text":s}])
    if first is None:return [user(q,True)]
    return [user(first,True),dict(role="assistant",content=[dict(type="text",text=reply)]),user(q,False)]

def pictured(key):
    p=ROOT/"pages"/(key+".png")
    if sha(p)!=key:raise ValueError("Changed table")
    with Image.open(p) as im:return im.convert("RGB")

def ex(chat,messages,page,answer):
    inp=chat.encode(messages,[pictured(page)])
    a=torch.tensor(chat.processor.tokenizer.encode(answer,add_special_tokens=False)+[chat.processor.tokenizer.eos_token_id],device=chat.device)
    ids=inp.input_ids[0]
    if ids.numel()>1536:raise ValueError("Table exceeds training context")
    return Example(inp,a,torch.cat([ids,a[:-1]]),ids.numel()-1)

def fit():
    if sha(PARENT)!=PARENT_SHA:raise ValueError("Unexpected start")
    timetable,maths=cohort("fit-bus"),cohort("fit-math")
    dialogue=json.loads((LOCAL/"turns.json").read_bytes())
    assert len(dialogue)>=512
    torch.manual_seed(20261212)
    chat=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",PARENT)
    params=list(chat.trainable().values())
    opt=torch.optim.AdamW(params,lr=.00002,weight_decay=.01,fused=True)
    ledger=[];start=time.monotonic()
    for i,(s,m) in enumerate(zip(timetable,maths,strict=True)):
        opt.zero_grad(set_to_none=True)
        q1,q2=s["questions"];a1,a2=s["answers"]
        batch=[ex(chat,turns(q1),s["page"],a1),ex(chat,turns(q2,q1,a1),s["page"],a2),
               ex(chat,turns(m["question"]),m["page"],m["answer"]),turn_example(chat,dialogue[i])]
        loss=sum(backward_group(chat,g) for g in subgroups(batch))/4
        for p in params:
            if p.grad is not None:p.grad.div_(4)
        grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        opt.step()
        ledger.append(dict(step=i+1,loss=loss,grad=grad,tokens=sum(r.target.numel() for r in batch)))
        if (i+1)%64==0:print("table fit",i+1,round(loss,4),flush=True)
    chat.save(ROOT/"table.safetensors")
    write(OUT/"fit.json",dict(checkpoint=sha(ROOT/"table.safetensors"),parent=PARENT_SHA,runner=sha(__file__),
        data=sha(OUT/"data.json"),ledger=ledger,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))


@torch.inference_mode()
def emit(model,proc,items):
    result=[]
    for i in range(0,len(items),4):
        group=items[i:i+4]
        text=[proc.apply_chat_template(r["messages"],tokenize=False,add_generation_prompt=True) for r in group]
        inp=proc(text=text,images=[pictured(r["page"]) for r in group],padding=True,return_tensors="pt").to("cuda")
        assert inp.input_ids.shape[1]<=4096
        raw=model.generate(**inp,do_sample=False,max_new_tokens=64)[:,inp.input_ids.shape[1]:].cpu().tolist()
        stops=model.generation_config.eos_token_id
        stops={stops} if isinstance(stops,int) else set(stops)
        for r,seq in zip(group,raw):
            end=next((j for j,t in enumerate(seq) if t in stops),None)
            ids=seq if end is None else seq[:end+1]
            result.append(dict(id=r["id"],page=r["page"],ids=ids,reply=proc.tokenizer.decode(ids,skip_special_tokens=True).strip(),stop="cap" if end is None else "eos"))
    return result

def evaluate():
    fit=json.loads((OUT/"fit.json").read_bytes())
    assert sha(ROOT/"table.safetensors")==fit["checkpoint"] and sha(__file__)==fit["runner"] and sha(PARENT)==PARENT_SHA
    # Only the pictured pages and questions enter any call to the decoder.
    ss=cohort("test-bus");ms=cohort("test-math")
    arms={}
    for arm,weight in [("stock",None),("dialogue",PARENT),("table",ROOT/"table.safetensors")]:
        start=time.monotonic()
        if weight is None:model,proc=load("stock")
        else:
            chat=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",weight)
            model,proc=chat.model.eval(),chat.processor
        proc.tokenizer.padding_side="left"
        outputs={}
        for condition in (["matched","exchanged"] if arm=="table" else ["matched"]):
            pages=[s["page"] for s in ss]
            if condition=="exchanged":pages=pages[1:]+pages[:1]
            first=emit(model,proc,[dict(id=s["id"],messages=turns(s["questions"][0]),page=p) for s,p in zip(ss,pages)])
            second=emit(model,proc,[dict(id=s["id"],messages=turns(s["questions"][1],s["questions"][0],r["reply"]),page=p) for s,p,r in zip(ss,pages,first)])
            outputs[condition]=[first,second]
        outputs["numeric"]=emit(model,proc,[dict(id=m["id"],messages=turns(m["question"]),page=m["page"]) for m in ms])
        p=OUT/(arm+".json.gz");p.write_bytes(gzip.compress(json.dumps(outputs,ensure_ascii=False).encode(),mtime=0))
        arms[arm]=dict(archive=sha(p),seconds=time.monotonic()-start)
        print(arm,arms[arm],flush=True)
        if weight is not None:del chat
        del model,proc
        gc.collect();torch.cuda.empty_cache()
    write(OUT/"freeze.json",dict(fit=sha(OUT/"fit.json"),arms=arms))

def score():
    frozen=json.loads((OUT/"freeze.json").read_bytes())
    assert sha(OUT/"fit.json")==frozen["fit"]
    ss=cohort("test-bus");ms=cohort("test-math")
    results={};hits={};ledger={}
    for arm,entry in frozen["arms"].items():
        p=OUT/(arm+".json.gz");assert sha(p)==entry["archive"]
        out=json.loads(gzip.decompress(p.read_bytes()))
        bytask={}
        for cond in ("matched","exchanged"):
            if cond not in out:continue
            a=[]
            for j,group in enumerate(out[cond]):
                h=[]
                for pred,s in zip(group,ss,strict=True):
                    assert pred["id"]==s["id"]
                    times=list(dict.fromkeys(re.findall(r"(?<![0-9])[0-9]{1,2}[:：][0-9]{2}(?![0-9])",pred["reply"].replace("：",":"))))
                    h.append(pred["stop"]=="eos" and times==s["answers"][j].split(" → "))
                bytask[cond+str(j+1)]=h;a.append(h)
            bytask[cond+"_both"]=[x and y for x,y in zip(*a)]
        numeric=[]
        for pred,m in zip(out["numeric"],ms,strict=True):
            assert pred["id"]==m["id"]
            ns=re.findall(r"-?\d+(?:\.\d+)?",pred["reply"].replace(",",""))
            numeric.append(bool(pred["stop"]=="eos" and ns and Decimal(ns[-1])==Decimal(m["answer"].replace(",",""))))
        bytask["numeric"]=numeric;hits[arm]=bytask
        results[arm]={k:dict(correct=sum(v),n=len(v)) for k,v in bytask.items()}
    compare={k:{other:paired(hits["table"][k],hits[other][k]) for other in ("stock","dialogue")} for k in ("matched_both","numeric")}
    passed=all(v["ci95"][0]>0 for v in compare["matched_both"].values()) and all(v["ci95"][0]>-.05 for v in compare["numeric"].values())
    write(OUT/"scores.json",dict(freeze=sha(OUT/"freeze.json"),results=results,comparisons=compare,matched_vs_exchanged=paired(hits["table"]["matched_both"],hits["table"]["exchanged_both"]),passed=passed,per_case=hits))
    print(results,compare,passed)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["fit","evaluate","score"]);a=p.parse_args().action
    if a=="score":score()
    else:
        lock=gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (fit if a=="fit" else evaluate)()
