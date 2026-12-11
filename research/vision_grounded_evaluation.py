"""Freeze actual chat outputs, score short answers and mask book answers for reading."""
import argparse
from collections import Counter
import fcntl
import gc
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np
from PIL import Image
import torch

from radial.vision_chat import PROMOTED, VisionChat
from research.chat_assets import checksum
from research.train_vision_chat import load_image
from research.vision_data import WORK, atom, digest
from research.vision_formation_pages import PRIVATE as OLD_PAGES, PUBLIC as PAGE_RECEIPT, targets
from research.vision_grounded_data import LOCAL, OUT, PARENT, RUN, STAGE, load, rows
from research.vision_paths import gpu_lock
from research.vision_reference_books import OUT as OLDBOOK
from research.vision_retention_data import comparison, panel
from research.vision_retention_score import BOOK, write_responses

MODES = ("page","exchanged","absent")


def picture(path, key):
    if checksum(path) != key:
        raise ValueError("Original image differs")
    with Image.open(path) as im:
        return im.convert("RGB")


def article_outputs(chat, cohort):
    result=[]
    for item in cohort:
        arm={}
        for mode,key in (("page",item["image"]),("exchanged",item["donor"])):
            reply=chat.answer(item["prompt"],picture(WORK/"images"/key,key),64)
            arm[mode]=dict(source=key, **reply)
        result.append(dict(group=item["group"], address=item["address"], arms=arm))
    return result


def book_outputs(chat):
    sources=load(PAGE_RECEIPT/"sources.json")["cases"]
    original=load(OLD_PAGES/"outputs.json")
    if checksum(OLD_PAGES/"outputs.json")!=load(PAGE_RECEIPT/"freeze.json")["outputs"]:
        raise ValueError("Original comparison changed")
    replies=[]
    for i,item in enumerate(sources):
        for j,(mode,key) in enumerate(zip(MODES,(item["source"],item["donor"],None))):
            prev=original[3*i+j]
            if (prev["head"],prev["arm"],prev["input"])!=(item["head"],mode,key):
                raise ValueError("Original sources differ")
            img=picture(OLD_PAGES/(key+".png"),key) if key else None
            answer=chat.answer(prev["prompt"],img,144)
            replies.append(dict(head=item["head"],arm=mode,input=key,prompt=prev["prompt"],**answer))
    return replies


def execution():
    prep=load(OUT/"preparation.json")
    key=prep["train"]["sha256"]
    stage_result=STAGE/"evidence/multimodal/rounds"/key/"result.json"
    train=load(stage_result)
    weights=LOCAL/"rounds"/key/"candidate.safetensors"
    if checksum(PROMOTED)!=PARENT or checksum(weights)!=train["candidate"] or train["bindings"]["parent"]!=PARENT:
        raise ValueError("Train or deployed model changed")
    if torch.cuda.device_count()!=1 or checksum(RUN/"articles.json")!=prep["held_sha"]:
        raise ValueError("A single GPU and the sealed article cohort are required")
    torch.manual_seed(20261218)
    torch.set_num_threads(2)
    cohort=load(RUN/"articles.json")
    for name,path in (("parent",PROMOTED),("candidate",weights)):
        dest=RUN/(name+"-outputs.json")
        if dest.exists():
            saved=load(dest)
            if saved["weights"]!=checksum(path) or saved["preparation"]!=checksum(OUT/"preparation.json"):
                raise ValueError("Stale partial evaluation")
            continue
        chat=VisionChat("cuda",path)
        result=dict(weights=checksum(path),preparation=checksum(OUT/"preparation.json"), articles=article_outputs(chat,cohort))
        if name=="candidate":
            result["books"]=book_outputs(chat)
            ds,_=panel()
            write_responses(chat,ds,RUN/"candidate-retention.json")
            earlier=load(Path("evidence/multimodal/rounds")/BOOK/"result.json")
            ledger=next(f for f in (WORK/"intake").glob("*.held.jsonl") if checksum(f)==earlier["bindings"]["intake_validation"])
            with torch.inference_mode():
                result["previous_book_bits"]=mean(float(chat.loss(r["prompt"],load_image(r),r["answer"])[0])/math.log(2)
                                                  for r in rows(ledger))
        else:
            result["books"]=load(OLD_PAGES/"outputs.json")
        atom(dest,result)
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    atom(OUT/"freeze.json",dict(parent=PARENT,candidate=checksum(weights),preparation=checksum(OUT/"preparation.json"),
        fit=checksum(stage_result),runner=checksum(Path(__file__)),files={
            f:checksum(RUN/f) for f in ("articles.json","parent-outputs.json","candidate-outputs.json","candidate-retention.json")}))
    print("frozen actual generations",flush=True)


def authenticated():
    freeze=load(OUT/"freeze.json")
    if any(checksum(RUN/f)!=key for f,key in freeze["files"].items()):
        raise ValueError("Output freeze changed")
    return {name:load(RUN/(name+"-outputs.json")) for name in ("parent","candidate")}


def masked():
    outputs=authenticated()
    references=targets()
    cards={}
    mapping={}
    for name,data in outputs.items():
        mapping[name]={m:[] for m in MODES}
        for i,reply in enumerate(data["books"]):
            ref=references[i//3]
            if ref["head"]!=reply["head"] or reply["arm"]!=MODES[i%3]:
                raise ValueError("Book roster changed")
            ticket=digest((ref["address"]+"\n"+reply["text"]+"\n"+reply["stop"]).encode())[:16]
            cards[ticket]=dict(ticket=ticket,head=ref["head"],reference=ref["answer"],reply=reply["text"],stop=reply["stop"])
            mapping[name][reply["arm"]].append(ticket)
    atom(RUN/"cards.json",[cards[k] for k in sorted(cards)])
    atom(RUN/"map.json",mapping)
    print("unique masked book answers",len(cards),flush=True)


# Explicit abstentions are counted on the wrong-article control. A short
# phrase like “没有” is also a possible factual span, so require an evidence cue.
DECLINE=re.compile(r"不足|无法(确定|判断|回答|得知|得出|从|找到)|未(提[及到]|说明|提供|给出)|[没有无不].{0,5}(提[及到]|相关信息|提供|给出|依据|根据|说明)|不能(据此|确定|判断|回答)|找不到|无从|无法作答")


def scores():
    data=authenticated()
    cohort=load(RUN/"articles.json")
    result={}
    for name,output in data.items():
        details=[]
        for case,item in zip(cohort,output["articles"],strict=True):
            if case["group"]!=item["group"]:
                raise ValueError("Article order differs")
            right,other=(item["arms"][s] for s in ("page","exchanged"))
            if (right["source"],other["source"])!=(case["image"],case["donor"]):
                raise ValueError("Article sources differ")
            f1,exact=comparison(right["text"],case["answers"],"zh")
            details.append(dict(address=case["address"],source=right["source"],f1=f1,exact=exact,
                decline=bool(DECLINE.search(other["text"])),answer=digest(right["text"].encode()),
                exchanged_answer=digest(other["text"].encode()),stops=[right["stop"],other["stop"]]))
        result[name]=dict(f1=mean(r["f1"] for r in details),exact=sum(r["exact"] for r in details),
            declined=sum(r["decline"] for r in details),rows=details)
    delta=np.array([b["f1"]-a["f1"] for a,b in zip(result["parent"]["rows"],result["candidate"]["rows"],strict=True)])
    result["difference"]=float(delta.mean())
    result["interval"]=np.quantile(np.random.default_rng(20261218).choice(delta,(10000,len(delta))).mean(1),[.025,.975]).tolist()
    atom(OUT/"articles.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=["predict","mask","score"])
    op=parser.parse_args().operation
    if op=="predict":
        with gpu_lock().open("a") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            execution()
    elif op=="mask":
        masked()
    else:
        scores()
