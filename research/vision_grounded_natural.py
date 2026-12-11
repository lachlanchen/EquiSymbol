"""Use the ordinary Chinese question on sixteen additional article images."""
import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from research.chat_assets import checksum
from research.vision_alphabet import FONT
from research.vision_data import WORK, atom, digest
from research.vision_grounded_data import CMRC, OUT, PARENT, RUN, LOCAL, articles, donor, load, normalize
from research.vision_paths import gpu_lock, ilm_root


def render_page(passage):
    font=ImageFont.truetype(str(FONT),26,index=2,layout_engine=ImageFont.Layout.BASIC)
    lines=[]
    line=""
    for symbol in passage:
        if symbol=="\n" or (line and font.getlength(line+symbol)>570):
            lines.append(line)
            line=""
        if symbol!="\n":
            line+=symbol
    if line:
        lines.append(line)
    page=Image.new("RGB",(624,60+36*len(lines)),(252,251,247))
    ink=ImageDraw.Draw(page)
    for i,line in enumerate(lines):
        ink.text((27,21+36*i),line,font=font,fill=(34,34,34))
    stream=io.BytesIO()
    page.save(stream,format="PNG")
    return stream.getvalue()


def reserve():
    raw=ilm_root()/"data/raw"
    titles,contexts=set(),set()
    for lang in ("zh","en"):
        for a in load(raw/"xquad"/f"xquad.{lang}.json")["data"]:
            titles.add(normalize(a["title"]))
            contexts.update(normalize(p["context"]) for p in a["paragraphs"])
    eligible=articles(raw/"cmrc2018/cmrc2018_dev.json",titles,contexts)
    previous=load(OUT/"preparation.json")
    if [r["group"] for r in eligible[:32]]!=[r["group"] for r in previous["articles"]]:
        raise ValueError("Primary article order changed")
    selected=eligible[32:48]
    assert len(selected)==16
    for r in selected:
        r["prompt"]=r["prompt"].removeprefix(CMRC)
        data=render_page(r["context"])
        r["image"]=digest(data)
        (WORK/"images"/r["image"]).write_bytes(data)
    cases=[{**{k:v for k,v in r.items() if k!="context"}, "donor":donor(selected,i)["image"]} for i,r in enumerate(selected)]
    atom(RUN/"natural.json",cases)
    atom(OUT/"natural-sources.json",dict(preparation=checksum(OUT/"preparation.json"),
        protocol=checksum(Path("research/vision-grounded-natural.md")),data=checksum(RUN/"natural.json"),
        cases=[dict(address=r["address"],group=r["group"],image=r["image"],donor=r["donor"],
                    prompt=digest(r["prompt"].encode())) for r in cases]))


def measure():
    import fcntl
    import gc
    import torch
    import numpy as np
    from statistics import mean
    from radial.vision_chat import VisionChat
    from research.vision_grounded_evaluation import article_outputs, DECLINE
    from research.vision_retention_data import comparison
    from research.vision_retention_score import BOOK
    with gpu_lock().open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        seal=load(OUT/"freeze.json")
        protocol=load(OUT/"natural-sources.json")
        if checksum(RUN/"natural.json")!=protocol["data"] or torch.cuda.device_count()!=1:
            raise ValueError("Changed cohort or GPU allocation")
        cases=load(RUN/"natural.json")
        key=load(OUT/"preparation.json")["train"]["sha256"]
        summary={}
        torch.set_num_threads(2)
        for label,path,pin in (("parent",WORK/"rounds"/BOOK/"candidate.safetensors",PARENT),
                                ("candidate",LOCAL/"rounds"/key/"candidate.safetensors",seal["candidate"])):
            if checksum(path)!=pin:
                raise ValueError("Weights changed")
            torch.manual_seed(20261218)
            chat=VisionChat("cuda",path)
            outputs=article_outputs(chat,cases)
            atom(RUN/(label+"-natural.json"),outputs)
            del chat
            gc.collect()
            torch.cuda.empty_cache()
            details=[]
            for r,o in zip(cases,outputs,strict=True):
                a,b=(o["arms"][m]["text"] for m in ("page","exchanged"))
                f1,exact=comparison(a,r["answers"],"zh")
                details.append(dict(group=r["group"],address=r["address"],f1=f1,exact=exact,
                    decline=bool(DECLINE.search(b)),characters=len(a),answer=digest(a.encode()),swapped=digest(b.encode())))
            summary[label]=dict(f1=mean(r["f1"] for r in details),exact=sum(r["exact"] for r in details),
                declined=sum(r["decline"] for r in details),mean_characters=mean(r["characters"] for r in details),
                outputs=checksum(RUN/(label+"-natural.json")),rows=details)
        delta=np.array([b["f1"]-a["f1"] for a,b in zip(summary["parent"]["rows"],summary["candidate"]["rows"])])
        summary["difference"]=float(delta.mean())
        summary["interval"]=np.quantile(np.random.default_rng(20261218).choice(delta,(10000,len(delta))).mean(1),[.025,.975]).tolist()
        summary.update(sources=checksum(OUT/"natural-sources.json"),freeze=checksum(OUT/"freeze.json"))
        atom(OUT/"natural.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["reserve","measure"])
    if p.parse_args().mode=="reserve":
        reserve()
    else:
        measure()
