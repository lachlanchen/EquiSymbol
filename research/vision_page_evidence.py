"""Fit and evaluate a page answerability probe on the single original GPU."""
import argparse
import fcntl
import gc
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from radial.vision_chat import PROMOTED,VisionChat
from radial.vision_evidence import EvidenceChat,SPECIALIST,state_feature
from research.chat_assets import checksum
from research.train_vision_chat import load_image
from research.vision_data import WORK,atom,digest,rank
from research.vision_formation_pages import PRIVATE as OLD_PAGES,PUBLIC as OLD_RECEIPT
from research.vision_grounded_data import CMRC,LOCAL,OUT,PARENT,RUN,articles,donor,load,normalize,rows,store_image
from research.vision_grounded_evaluation import article_outputs,picture
from research.vision_paths import gpu_lock,ilm_root
from research.vision_retention_data import comparison
from research.vision_retention_score import BOOK

PUBLIC=Path("evidence/multimodal/page-evidence")
PRIVATE=WORK/"page-evidence"
CONFIG=Path("models/vision-chat/controls/page-evidence.json")


def mixed_question(prompt,i):
    return prompt if i%2==0 else prompt.removeprefix(CMRC)


def reserve():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    raw=ilm_root()/"data/raw"
    titles,contexts=set(),set()
    for lang in ("en","zh"):
        for a in load(raw/"xquad"/f"xquad.{lang}.json")["data"]:
            titles.add(normalize(a["title"]))
            contexts.update(normalize(p["context"]) for p in a["paragraphs"])
    d=raw/"cmrc2018/cmrc2018_dev.json"
    eligible=articles(d,titles,contexts)
    existing=load(OUT/"preparation.json")["articles"]+load(OUT/"natural-sources.json")["cases"]
    if [r["group"] for r in eligible[:48]]!=[r["group"] for r in existing]:
        raise ValueError("Earlier article ranks changed")
    selected=eligible[48:80]
    if len(selected)!=32:
        raise ValueError("Too few unseen articles")
    for a in load(d)["data"]:
        titles.add(normalize(a["title"]))
        contexts.update(normalize(p["context"]) for p in a["paragraphs"])
    pool=articles(raw/"cmrc2018/cmrc2018_train.json",titles,contexts)
    initial=rows(LOCAL/"queue/grounded-pages.jsonl")
    old={r["group"] for r in initial if r["source"]=="page/reading"}
    if old!={r["group"] for r in pool[12:492]}:
        raise ValueError("Earlier training selection changed")
    fit,cal=pool[12:268],pool[492:572]
    if len(cal)!=80:
        raise ValueError("Calibration cohort incomplete")
    parts={}
    for name,group in (("fit",fit),("calibration",cal),("test",selected)):
        for r in group:
            r["image"]=store_image(r["context"])
        part=[]
        for i,r in enumerate(group):
            other=donor(group,i)["image"]
            prompt=mixed_question(r["prompt"],i)
            if name=="test":
                part.append(dict(group=r["group"],address=r["address"],answers=r["answers"],prompt=prompt,image=r["image"],donor=other))
            else:
                for label,image in ((0,r["image"]),(1,other)):
                    part.append(dict(group=r["group"],prompt=prompt,image=image,label=label))
        parts[name]=part
    books={r["group"] for r in initial if r["source"]=="page/formation"}
    for r in initial:
        if r["group"] in books and r.get("image"):
            parts["fit"].append(dict(group=r["group"],prompt=r["prompt"],image=r["image"],label=int(r["source"].startswith("exchange/"))))
    original=rows(WORK/"train.jsonl")
    for task in ("translation","chart","science"):
        chosen=sorted((r for r in original if r["task"]==task and r.get("image")),key=lambda r:rank("page-evidence/"+r["group"]))
        for name,subset in (("fit",chosen[:32]),("calibration",chosen[32:48])):
            parts[name].extend(dict(group=r["group"],prompt=r["prompt"],image=r["image"],label=0) for r in subset)
    group_sets=[{r["group"] for r in v} for v in parts.values()]
    assert all(not group_sets[i]&group_sets[j] for i,j in ((0,1),(0,2),(1,2)))
    for name,records in parts.items():
        atom(PRIVATE/(name+".json"),records)
    receipt=dict(parent=PARENT,specialist=checksum(SPECIALIST),protocol=checksum(Path("research/vision-page-evidence.md")),
        source=checksum(OUT/"preparation.json"),files={k:checksum(PRIVATE/(k+".json")) for k in parts},
        counts={k:len(v) for k,v in parts.items()},cases=[{k:r[k] for k in ("group","address","image","donor")} for r in parts["test"]])
    atom(PUBLIC/"reservation.json",receipt)


def training(public=PUBLIC,private=PRIVATE,config=CONFIG):
    reg=load(public/"reservation.json")
    if checksum(PROMOTED)!=PARENT or checksum(SPECIALIST)!=reg["specialist"]:
        raise ValueError("Wrong language models")
    chat=VisionChat("cuda",SPECIALIST)
    arrays={}
    start=monotonic()
    for name in ("fit","calibration"):
        path=private/(name+".json")
        if checksum(path)!=reg["files"][name]:
            raise ValueError("Source projection changed")
        X,y=[],[]
        for r in load(path):
            image=picture(WORK/"images"/r["image"],r["image"])
            feature=state_feature(chat,chat.inputs(r["prompt"],image))
            X.append(feature); y.append(r["label"])
        arrays[name]=np.asarray(X,np.float64),np.asarray(y)
        print("extracted",name,len(y),flush=True)
    np.savez_compressed(private/"frozen-features.npz", **{name:values[0] for name,values in arrays.items()})
    x,y=arrays["fit"]
    solver=LogisticRegression(C=20,class_weight="balanced",solver="liblinear",random_state=20261220,max_iter=1000).fit(x,y)
    features,labels=arrays["calibration"]
    scores=solver.decision_function(features)
    candidates=[np.nextafter(scores.max(),np.inf),*np.unique(scores)]
    calibration=load(private/"calibration.json")
    ordinary=np.array(["genuine_book" not in r for r in calibration]) & (labels==0)
    protected=np.array([r.get("genuine_book",False) for r in calibration])
    legal=[float(t) for t in candidates if ((scores>=t)&ordinary).sum()<=int(.01*ordinary.sum())
           and not (scores[protected]>=t).any()]
    threshold=max(legal,key=lambda t:(int(((scores>=t)&(labels==1)).sum()),float(t)))
    atom(config,dict(parent=PARENT,specialist=reg["specialist"],reservation=checksum(public/"reservation.json"),
        coefficients=solver.coef_[0].tolist(),bias=float(solver.intercept_[0]),threshold=threshold))
    def stat(f,y):
        predictions=solver.decision_function(f)>=threshold
        return dict(positive=int(y.sum()),negative=int((1-y).sum()),true_switch=int((predictions & (y==1)).sum()),
                    false_switch=int((predictions & (y==0)).sum()))
    atom(public/"fit.json",dict(config=checksum(config),runtime=checksum(Path("radial/vision_evidence.py")),implementation=checksum(Path(__file__)),
        training=stat(x,y),calibration=stat(features,labels),parameters=features.shape[1]+1,
        seconds=monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated()))
    print("learned evidence layer",load(public/"fit.json")["calibration"],flush=True)


def evaluate(public=PUBLIC,private=PRIVATE,config=CONFIG):
    reg=load(public/"reservation.json")
    cases=load(private/"test.json")
    if checksum(private/"test.json")!=reg["files"]["test"] or checksum(config)!=load(public/"fit.json")["config"]:
        raise ValueError("Changed test or fitted evidence layer")
    timings={}
    for name in ("parent","fitted"):
        t=monotonic()
        chat=VisionChat("cuda",PROMOTED) if name=="parent" else EvidenceChat("cuda",PROMOTED,config)
        restored=monotonic()
        responses=article_outputs(chat,cases)
        timings[name]=dict(restore=restored-t,requests=monotonic()-restored,n=2*len(cases))
        atom(private/(name+"-answers.json"),responses)
        additional=private/"book-check.json"
        if additional.exists():
            if checksum(additional)!=reg["files"]["book-check"]:raise ValueError("Additional book addresses changed")
            checks=[]
            for r in load(additional):
                a=chat.answer(r["prompt"],picture(WORK/"images"/r["image"],r["image"]),144)
                checks.append(dict(group=r["group"],input=r["image"],output=a))
            atom(private/(name+"-additional.json"),checks)
        if name=="fitted":
            # Use actual integrated responses on the same original book images and prompts.
            ref=load(OLD_PAGES/"outputs.json")
            checks=[]
            for r in ref:
                if r["arm"]!="page":continue
                key=r["input"]
                a=chat.answer(r["prompt"],picture(OLD_PAGES/(key+".png"),key),144)
                checks.append(dict(head=r["head"],input=key,output=a))
            atom(private/"book-answers.json",checks)
            from research.vision_printed_language import evaluate_pictures
            from research.train_vision_chat import correctness
            dev=rows(WORK/"validation.jsonl")
            original=load(WORK/"rounds"/BOOK/"development-after.json")
            visual=[]
            for r in dev:
                if r["task"] in ("chart","science"):
                    a=chat.answer(r["prompt"],load_image(r),40)
                    score=correctness(r["task"],a["text"],r["answer"])
                    old=next(z for z in original["rows"] if z["group"]==r["group"])
                    visual.append(dict(group=r["group"],before=old["score"],after=score,switched=a["evidence"]["selected"]))
            atom(private/"visual.json",visual)
            evaluate_pictures(chat,dev,private/"printed.json",correctness)
            from research.vision_retention_data import panel
            from research.vision_retention_score import write_responses
            ds,_=panel()
            write_responses(chat,ds,private/"text.json")
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    files=("parent-answers.json","fitted-answers.json","book-answers.json","visual.json","printed.json","text.json")
    if (private/"book-check.json").exists():
        files+=("parent-additional.json","fitted-additional.json")
    atom(public/"freeze.json",dict(config=checksum(config),source=checksum(public/"reservation.json"),
         files={f:checksum(private/f) for f in files},timings=timings))
    print("fresh output freeze",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["reserve","run"])
    if p.parse_args().mode=="reserve":
        reserve()
    else:
        with gpu_lock().open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if torch.cuda.device_count()!=1:raise ValueError("Expose only GPU0")
            torch.set_num_threads(2)
            if not (PUBLIC/"fit.json").exists():
                training()
                gc.collect()
                torch.cuda.empty_cache()
            if not (PUBLIC/"freeze.json").exists():evaluate()
