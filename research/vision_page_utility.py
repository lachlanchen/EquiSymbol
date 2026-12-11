"""Fit the same image-state selector on page-update utility, including held dictionary calibration."""
import argparse
import fcntl
import gc
from pathlib import Path
import re

import torch

from research.chat_assets import checksum
from research.vision_data import WORK,atom,rank
from research.vision_grounded_data import CMRC,LOCAL,OUT,articles,donor,load,normalize,rows,store_image
from research.vision_page_evidence import PRIVATE as OLD, PUBLIC as OLD_PUBLIC, evaluate,training
from research.vision_paths import gpu_lock,ilm_root

PRIVATE=WORK/"page-utility"
PUBLIC=Path("evidence/multimodal/page-utility")
CONFIG=Path("models/vision-chat/controls/page-utility.json")


def book_question(head,style):
    return (f"请根据书页，用一两句解释「{head}」的早期字形画了什么或怎样构成。若没有该字的书页或材料不足，请说明。",
            f"这页讲的「{head}」，早期是什么样子？",
            f"请读图后解释「{head}」的造字依据。图中若找不到相关说明，请直接指出。")[style]


def reserve():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    first=load(OLD_PUBLIC/"reservation.json")
    parts={}
    for name in ("fit","calibration"):
        path=OLD/(name+".json")
        if checksum(path)!=first["files"][name]:raise ValueError("Earlier training sources changed")
        parts[name]=load(path)
    initial=rows(LOCAL/"queue/grounded-pages.jsonl")
    books=sorted((r for r in initial if r["source"]=="page/formation"),key=lambda r:rank("book-utility/"+r["group"]))
    if len(books)!=168:raise ValueError("Dictionary source count changed")
    ids={r["group"] for r in books}
    parts["fit"]=[r for r in parts["fit"] if r["group"] not in ids]
    for name,group in (("fit",books[:104]),("calibration",books[104:152]),("book-check",books[152:])):
        if name=="book-check":parts[name]=[]
        for i,r in enumerate(group):
            head=re.search("「(.+?)」",r["prompt"])[1]
            if name=="book-check":
                parts[name].append(dict(group=r["group"],image=r["image"],prompt=f"从图里这段文字判断，「{head}」的古文字形描绘了什么？"))
                continue
            for style in range(3):
                for match in (True,False):
                    other=group[(i+1)%len(group)]
                    parts[name].append(dict(group=r["group"],prompt=book_question(head,style),
                        image=r["image"] if match else other["image"],label=0,genuine_book=match))
    raw=ilm_root()/"data/raw"; titles,contexts=set(),set()
    for lang in ("en","zh"):
        for a in load(raw/"xquad"/f"xquad.{lang}.json")["data"]:
            titles.add(normalize(a["title"]))
            contexts.update(normalize(p["context"]) for p in a["paragraphs"])
    pool=articles(raw/"cmrc2018/cmrc2018_dev.json",titles,contexts)
    if [r["group"] for r in pool[48:80]]!=[r["group"] for r in first["cases"]]:raise ValueError("Earlier test roster differs")
    group=pool[80:112]
    if len(group)!=32:raise ValueError("Too few new articles")
    for r in group:r["image"]=store_image(r["context"])
    parts["test"]=[dict(group=r["group"],address=r["address"],answers=r["answers"],image=r["image"],donor=donor(group,i)["image"],
        prompt=r["prompt"] if i%2==0 else r["prompt"].removeprefix(CMRC)) for i,r in enumerate(group)]
    groups=[{r["group"] for r in values} for values in parts.values()]
    if any(x&y for i,x in enumerate(groups) for y in groups[i+1:]):raise ValueError("Article or book split overlap")
    for name,values in parts.items():atom(PRIVATE/(name+".json"),values)
    atom(PUBLIC/"reservation.json",dict(parent=first["parent"],specialist=first["specialist"],earlier=checksum(OLD_PUBLIC/"decision.json"),
        protocol=checksum(Path("research/vision-page-utility.md")),counts={k:len(v) for k,v in parts.items()},
        files={k:checksum(PRIVATE/(k+".json")) for k in parts}, cases=[{k:r[k] for k in ("group","address","image","donor")} for r in parts["test"]]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["reserve","run"])
    if p.parse_args().mode=="reserve":
        reserve()
    else:
        with gpu_lock().open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            if torch.cuda.device_count()!=1:raise ValueError("Expose only GPU0")
            torch.set_num_threads(2)
            if not (PUBLIC/"fit.json").exists():
                training(PUBLIC,PRIVATE,CONFIG)
                gc.collect(); torch.cuda.empty_cache()
            if not (PUBLIC/"freeze.json").exists():evaluate(PUBLIC,PRIVATE,CONFIG)
