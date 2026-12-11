"""Fit the isolated image connection and score new free responses from three models."""
import argparse
import fcntl
import gc
import gzip
import hashlib
import json
import os
import re
import time
from decimal import Decimal
from pathlib import Path

import torch

from radial.long_vision import LongVisionChat
from radial.vision_batch import backward_group, subgroups
from radial.vision_bridge import VisionBridgeChat
from research.public_qa_data import sha, write
from research.public_qa_run import CONTROLS, load
from research.public_qa_score import grade, paired
from research.table_reasoning import ex, pictured, turns
from research.table_reasoning_data import OUT as PREVIOUS
from research.vision_bridge_data import OUT, LOCAL, cohort, read
from research.vision_paths import gpu_lock

PREVIOUS_WEIGHT = CONTROLS / "pictured-table.safetensors"
CHECKPOINT = LOCAL / "bridge.safetensors"
ARM_NAMES = ("bridge", "previous", "stock")
PROBE = "请把这句话翻译成英文：我会在星期五把书还给你。"


def fit():
    if sha(PREVIOUS_WEIGHT)!=read(PREVIOUS/"fit.json")["checkpoint"]:
        raise ValueError("Unexpected motor initialization")
    torch.manual_seed(20261213)
    chat = VisionBridgeChat("cuda", initial_motor=PREVIOUS_WEIGHT)
    parameters = chat.trainable()
    visual = [v for k,v in parameters.items() if k.startswith("model.visual.")]
    motor = [v for k,v in parameters.items() if k.startswith("lm_head.motor.")]
    assert len(visual)==8 and len(motor)==4 and len(parameters)==12
    opt = torch.optim.AdamW([dict(params=visual,lr=1e-4),dict(params=motor,lr=2e-5)],weight_decay=.01,fused=True)
    maths, bus, words = [cohort(k+"-fit") for k in ("math","bus","reading")]
    ledger = []
    start = time.monotonic()
    for step,(m,b,w) in enumerate(zip(maths,bus,words,strict=True),1):
        opt.zero_grad(set_to_none=True)
        q1,q2 = b["questions"]
        a1,a2 = b["answers"]
        batch = [ex(chat,turns(m["question"]),m["page"],m["worked"]),
                 ex(chat,turns(q1),b["page"],a1),ex(chat,turns(q2,q1,a1),b["page"],a2),
                 ex(chat,turns(w["question"]),w["page"],w["answer"])]
        loss = sum(backward_group(chat,g) for g in subgroups(batch))/len(batch)
        for p in parameters.values():
            p.grad.div_(len(batch))
        vn = float(torch.nn.utils.clip_grad_norm_(visual,1.0,error_if_nonfinite=True))
        mn = float(torch.nn.utils.clip_grad_norm_(motor,1.0,error_if_nonfinite=True))
        opt.step()
        ledger.append(dict(step=step,loss=loss,visual_grad=vn,ink_grad=mn,tokens=sum(r.target.numel() for r in batch)))
        if step%64==0:
            print("bridge update",step,loss,flush=True)
    chat.save(CHECKPOINT)
    write(OUT/"fit.json",dict(data=sha(OUT/"data.json"),checkpoint=sha(CHECKPOINT),motor_parent=sha(PREVIOUS_WEIGHT),
        source={p:sha(p) for p in ("radial/vision_bridge.py","research/vision_bridge_trial.py","research/vision_bridge_data.py")},
        parameters={k:p.numel() for k,p in parameters.items()},total_parameters=sum(p.numel() for p in chat.model.parameters()),
        target_tokens=sum(r["tokens"] for r in ledger),loop_seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
        peak_allocated=torch.cuda.max_memory_allocated(),ledger=ledger))


@torch.inference_mode()
def emit(model, proc, requests, cap):
    output = []
    stop_ids = model.generation_config.eos_token_id
    stops = {stop_ids} if isinstance(stop_ids,int) else set(stop_ids)
    for start in range(0,len(requests),12):
        group = requests[start:start+12]
        prompts = [proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True) for _,msg,_ in group]
        inp = proc(text=prompts,images=[pictured(src) for _,_,src in group],return_tensors="pt",padding=True).to("cuda")
        assert inp.input_ids.shape[1]<=4096
        generated = model.generate(**inp,do_sample=False,max_new_tokens=cap)[:,inp.input_ids.shape[1]:].cpu().tolist()
        for (key,_,src),seq in zip(group,generated,strict=True):
            k = next((i for i,t in enumerate(seq) if t in stops),None)
            ids = seq[:k+1] if k is not None else seq
            output.append(dict(id=key,page=src,ids=ids,stop="eos" if k is not None else "cap",
                               reply=proc.tokenizer.decode(ids,skip_special_tokens=True).strip()))
    return output


@torch.inference_mode()
def text_probe(model,proc):
    prompt = proc.apply_chat_template([dict(role="user",content=[dict(type="text",text=PROBE)])],
                                     tokenize=False,add_generation_prompt=True)
    inp = proc(text=[prompt],return_tensors="pt").to("cuda")
    logits = model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1].contiguous()
    ids = model.generate(**inp,do_sample=False,max_new_tokens=64)[0,inp.input_ids.shape[1]:].tolist()
    return dict(prompt=PROBE,logits=hashlib.sha256(logits.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                ids=ids,reply=proc.tokenizer.decode(ids,skip_special_tokens=True))


def evaluate():
    receipt = read(OUT/"fit.json")
    if sha(CHECKPOINT)!=receipt["checkpoint"] or sha(PREVIOUS_WEIGHT)!=receipt["motor_parent"]:
        raise ValueError("Changed model")
    maths,bus,words = [cohort(k) for k in ("math","bus","reading")]
    files, probes = {}, {}
    for arm in ARM_NAMES:
        if arm=="stock":
            model,proc = load("stock")
        else:
            chat = VisionBridgeChat("cuda",checkpoint=CHECKPOINT) if arm=="bridge" else LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",PREVIOUS_WEIGHT)
            model,proc = chat.model.eval(), chat.processor
        proc.tokenizer.padding_side="left"
        start=time.monotonic()
        probes[arm]=text_probe(model,proc)
        answers={}
        for name,items,limit in (("math",maths,512),("reading",words,64)):
            answers[name]=emit(model,proc,[(r["id"],turns(r["question"]),r["page"]) for r in items],limit)
        answers["bus_first"]=emit(model,proc,[(r["id"],turns(r["questions"][0]),r["page"]) for r in bus],512)
        answers["bus_second"]=emit(model,proc,[(r["id"],turns(r["questions"][1],r["questions"][0],a["reply"]),r["page"]) for r,a in zip(bus,answers["bus_first"],strict=True)],512)
        path=OUT/(arm+".json.gz")
        path.write_bytes(gzip.compress(json.dumps(answers,ensure_ascii=False).encode(),mtime=0))
        files[arm]=dict(sha256=sha(path),seconds=time.monotonic()-start)
        print("finished",arm,files[arm],flush=True)
        if arm!="stock":
            del chat
        del model,proc
        gc.collect()
        torch.cuda.empty_cache()
    assert probes["bridge"]==probes["stock"]
    write(OUT/"freeze.json",dict(arms=files,text_probe=probes,fit=sha(OUT/"fit.json"),data=sha(OUT/"data.json")))


def result():
    frozen=read(OUT/"freeze.json")
    assert frozen["fit"]==sha(OUT/"fit.json") and frozen["data"]==sha(OUT/"data.json")
    sets={k:cohort(k) for k in ("math","reading","bus")}
    hits, summary = {}, {}
    for arm in ARM_NAMES:
        path=OUT/(arm+".json.gz")
        assert sha(path)==frozen["arms"][arm]["sha256"]
        ans=json.loads(gzip.decompress(path.read_bytes()))
        h={}
        for name,stream in ans.items():
            origin=sets["bus" if name.startswith("bus_") else name]
            flags=[]
            for case,pred in zip(origin,stream,strict=True):
                assert (case["id"],case["page"])==(pred["id"],pred["page"])
                text=pred["reply"].replace("：",":")
                if name=="math":
                    ns=re.findall(r"-?\d+(?:\.\d+)?",text.replace(",",""))
                    ok=bool(ns and Decimal(ns[-1])==Decimal(case["answer"].replace(",","")))
                elif name=="reading":
                    ok=grade(dict(**pred,task="xquad_image"),case["answer"])["hit"]
                else:
                    times=list(dict.fromkeys(re.findall(r"(?<![0-9])[0-9]{1,2}:[0-9]{2}(?![0-9])",text)))
                    ok=times==case["answers"][int(name=="bus_second")].split(" → ")
                flags.append(bool(ok and pred["stop"]=="eos"))
            h[name]=flags
        h["bus"]=list(map(all,zip(h["bus_first"],h["bus_second"],strict=True)))
        hits[arm]=h
        summary[arm]=dict(correct={k:sum(v) for k,v in h.items()},tokens={k:sum(len(r["ids"]) for r in v) for k,v in ans.items()},
                          caps={k:sum(r["stop"]=="cap" for r in v) for k,v in ans.items()})
    diffs={t:{arm:paired(hits["bridge"][t],hits[arm][t]) for arm in ("previous","stock")} for t in sets}
    low=lambda t,a: diffs[t][a]["ci95"][0]
    qualified=(low("math","previous")>0 and low("math","stock")>-.10 and low("bus","previous")>-.10 and low("reading","previous")>-.10)
    write(OUT/"result.json",dict(freeze=sha(OUT/"freeze.json"),n={t:len(v) for t,v in sets.items()},
          arms=summary,comparisons=diffs,qualified=qualified,per_case=hits))
    print(summary,"qualified",qualified,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","evaluate","score"))
    action=p.parse_args().action
    if action=="score":
        result()
    else:
        with gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            (fit if action=="fit" else evaluate)()
