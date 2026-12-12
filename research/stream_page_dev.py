"""Whole image measurements. The only reader input is the original image."""
from collections import defaultdict, Counter
from pathlib import Path
import re
import time

import cv2
import numpy as np
import torch
from rapidfuzz.distance.Levenshtein import distance

from research.stream_legend import ROOT,EVIDENCE,sha,read,write
from research.stream_pages import pages,PUBLIC
from research.stream_read_dev import restore,save
from research.stream_probe import match,totals


def compact(s):
    return "".join(s.split())


def contains(book,label,text):
    if book.startswith("jin-"):
        return label in re.findall(r"[A-Za-z]+",text)
    return compact(label) in compact(text)


def in_area(anchor,row):
    w,h = row["size"]
    a,b,c,d = anchor["box"]
    middle,margin=(b+d)*.5,(d-b)*.25
    texts=[]
    for line in row["rows"]:
        left,top,right,bottom=line["box"]
        if (bottom/h>=middle-margin and top/h<=middle+margin
            and left/w<c and right/w>a):
            texts.append(line["text"])
    return "\n".join(texts)


def originals(rows):
    groups=defaultdict(list)
    results={}
    for r in rows:
        groups[r["book"]].append(r)
    for book,group in groups.items():
        out=Counter(pages=len(group))
        for src,other in zip(group,group[1:]+group[:1]):
            assert src["png"]!=other["png"]
            out["lines"]+=len(src["rows"])
            for a in src["anchors"]:
                out["anchors"]+=1
                for suffix,ref in (("",src),("_exchanged",other)):
                    out["area"+suffix]+=int(contains(book,a["text"],in_area(a,ref)))
                    out["anywhere"+suffix]+=int(contains(book,a["text"],ref["text"]))
        results[book]=dict(out)
    return results


def typeset(rows):
    groups=defaultdict(list)
    for src in rows:
        for key in ["all",src["layout"],src["effect"],src["layout"]+"/"+src["effect"],
                    "missing" if src["missing"] else "covered"]:
            groups[key].append(src)
    out={}
    for k,group in groups.items():
        agg=totals([match(g["label"],g["text"]) for g in group])
        agg["raw_cer"]=sum(distance(g["label"],g["text"]) for g in group)/sum(
                           len(g["label"]) for g in group)
        out[k]=agg
    return out


def inference(model,part,category,tag):
    start=time.monotonic()
    rows=[]
    target=ROOT/(tag+"-"+category+".jsonl.gz")
    if target.exists():
        raise FileExistsError(target)
    for i,(card,image) in enumerate(pages(part,category)):
        t=time.perf_counter()
        answer=model(image)
        secs=time.perf_counter()-t
        assert model({"ids":answer.ids}).text==answer.text==model(answer.text).text
        data=card.copy()
        if category=="typeset":
            data["label"]=data.pop("text")
        rows.append({**data,**answer.payload(),"seconds":secs})
        if (i+1)%20==0:
            print(category,i+1,round(time.monotonic()-start,2),flush=True)
    digest=save(target,rows)
    timings=np.array([r["seconds"] for r in rows])
    results=originals(rows) if category=="original" else typeset(rows)
    for k,rec in results.items():
        if category=="original":
            print(k,rec)
        elif "/" not in k:
            print(k,rec["raw"],rec["exact"],rec["examples"],round(rec["cer"],5))
    return dict(raw=digest,pages=len(rows),seconds=float(timings.sum()),
                p50=float(np.median(timings)),p95=float(np.quantile(timings,.95)),results=results)


def run(model,pins,version,part="dev"):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    tag="pages-"+part+"-"+version
    pins.update(pages=sha(PUBLIC),collector=sha(Path(__file__)),
                dataset=sha("research/stream_pages.py"))
    assert read(PUBLIC)["code"]==pins["dataset"]
    results={category:inference(model,part,category,tag) for category in ("typeset","original")}
    target=EVIDENCE/(tag+".json")
    write(target,dict(version=version,part=part,pins=pins,**results))
    print("closed",sha(target),flush=True)


if __name__=="__main__":
    import sys
    run(*restore("continued"),sys.argv[1])
