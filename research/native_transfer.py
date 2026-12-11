"""Independent-source, greedy free evaluations of a specified portable checkpoint."""
import argparse
from collections import Counter
import hashlib
import json
import os
import sqlite3
import tarfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch
from safetensors.torch import load_file

from radial.native_glyph import NativeGlyphLM, codec
from research.native_glyph_data import (DB, PAIRS, PUBLIC, RUN, OCR_PROMPT, held_number, put, read, sha)
from research.score_formation_views import grade
from research.formation_views import FAMILY
from research.vision_paths import raw_root


def order(s):
    return hashlib.sha256(("native-transfer-v1/"+s).encode()).digest()


def normalized(s):
    return " ".join(s.casefold().split())


def reserve():
    roster=read(PAIRS/"held.json")[:16]
    numbers=sorted((str(i) for i in range(1000,10000) if held_number(str(i))),key=order)[:32]
    dataset=raw_root()/"flores101/flores101_dataset.tar.gz"
    with tarfile.open(dataset,"r:gz") as f:
        def lines(lang):
            return f.extractfile(f"flores101_dataset/dev/{lang}.dev").read().decode().splitlines()
        rows=list(zip(lines("eng"),lines("zho_simpl"),strict=True))
    available={normalized(s) for row in rows for s in row}
    seen=set()
    with sqlite3.connect(f"file:{DB}?mode=ro&immutable=1",uri=True) as db:
        for (payload,) in db.execute("select payload from samples where domain='translation'"):
            r=json.loads(payload)
            seen.update({normalized(r["en"]),normalized(r["zh"])} & available)
    eligible=[i for i,(en,zh) in enumerate(rows) if normalized(en) not in seen and normalized(zh) not in seen]
    chosen=sorted(eligible,key=lambda i:order(rows[i][0]))[:16]
    data=dict(numbers=numbers,characters=roster,translations=[dict(index=i,en=rows[i][0],zh=rows[i][1]) for i in chosen])
    put(RUN/"transfer.json",data)
    put(PUBLIC/"transfer-reservation.json",dict(numbers=numbers,edition_heads=[r["head"] for r in roster],
        translations=chosen,eligible_translations=len(eligible),source=sha(dataset),roster=sha(RUN/"transfer.json"),
        protocol=sha(PUBLIC/"transfer-protocol.md")))


def serif(number,index):
    im=Image.new("L",(180,70),255)
    ImageDraw.Draw(im).text((14+index%5,3+index%3),number,fill=0,font=ImageFont.truetype("DejaVuSerif.ttf",45))
    return im


def chrf(a,b):
    a,b=normalized(a),normalized(b)
    scores=[]
    for n in range(1,min(6,len(b))+1):
        def grams(s):
            return Counter(s[i:i+n] for i in range(len(s)-n+1))
        x,y=grams(a),grams(b)
        match=(x & y).total()
        scores.append(5*match/(4*y.total()+x.total()))
    return sum(scores)/max(1,len(scores))


def edit_cost(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]


def measure(folder, dest):
    torch.set_num_threads(2)
    reservation=read(PUBLIC/"transfer-reservation.json")
    assert sha(RUN/"transfer.json")==reservation["roster"]
    panel=read(RUN/"transfer.json")
    receipt=read(folder/"release.json")
    assert sha(folder/"model.safetensors")==receipt["weights"]
    if receipt.get("source_copy_rank"):
        from radial.native_chat import restore
        model,tok,_=restore(folder)
    else:
        model=NativeGlyphLM()
        model.load_state_dict(load_file(str(folder/"model.safetensors")),strict=True)
        model.eval()
        tok=codec()
    def answer(prompt,picture,limit):
        reply,_=model.reply(tok,[("user",prompt)],picture,limit)
        return reply
    rows=[]
    numbers=panel["numbers"]
    for i,n in enumerate(numbers):
        r=answer(OCR_PROMPT,serif(n,i),12)
        rows.append(dict(task="unseen_font",target=n,matched=r["text"]==n and r["stop"]=="eos",
            exchanged=r["text"]==numbers[(i+1)%len(numbers)] and r["stop"]=="eos",edit=edit_cost(r["text"],n),**r))
    for row in panel["characters"]:
        for view in ("duan_full","duan_partial"):
            with Image.open(row[view]) as im:
                r=answer(row["prompt"],im,96)
            g=grade(row,r)
            text=FAMILY(r["text"]).replace("《","").replace("》","")
            false_absence=any(s in text for s in ("没有说文释文","没有释文","无释文","没有释义","未给出释文"))
            correct=g["joint"] if view=="duan_full" else g["stages"] and g["abstains"] and not false_absence
            rows.append(dict(task=view,head=row["head"],source=sha(row[view]),matched=bool(correct and g["eos"]),
                roles=g["formation"],stages=g["stages"],false_absence=false_absence,**r))
    for row in panel["translations"]:
        for src,dst in (("zh","en"),("en","zh")):
            prompt=("Translate into English." if dst=="en" else "请翻译成中文。")+"\n"+row[src]
            r=answer(prompt,None,96)
            rows.append(dict(task=src+"-"+dst,index=row["index"],chrf=chrf(r["text"],row[dst]),
                matched=normalized(r["text"])==normalized(row[dst]),**r))
    totals={}
    for task in sorted({r["task"] for r in rows}):
        grp=[r for r in rows if r["task"]==task]
        vals=dict(n=len(grp),exact=sum(r["matched"] for r in grp),eos=sum(r["stop"]=="eos" for r in grp))
        for key in ("exchanged","false_absence","roles","stages"):
            if key in grp[0]:
                vals[key]=sum(r[key] for r in grp)
        for key in ("chrf","edit"):
            if key in grp[0]:
                vals[key]=sum(r[key] for r in grp)/len(grp)
        totals[task]=vals
    put(dest,dict(step=receipt["step"],weights=receipt["weights"],roster=reservation["roster"],totals=totals,answers=rows))
    print(totals,flush=True)


def capture(step,folder):
    receipt=read(RUN/"checkpoint.json")
    if receipt["step"]!=step:
        raise ValueError(f"Expected step {step}, got {receipt['step']}")
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/"model.safetensors"
    if target.exists():
        if sha(target)!=receipt["weights"]:
            raise ValueError("The existing snapshot belongs to another checkpoint")
    else:
        os.link(RUN/"preview.safetensors",target)
        if sha(target)!=receipt["weights"]:
            target.unlink()
            raise ValueError("Checkpoint switched while capturing")
    put(folder/"release.json",{k:receipt[k] for k in ("step","weights","targets","domains","active_seconds")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("reserve","capture","measure"))
    p.add_argument("--step",type=int)
    p.add_argument("--folder",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.action=="reserve":
        reserve()
    elif a.action=="capture":
        capture(a.step,a.folder)
    else:
        measure(a.folder,a.out)
