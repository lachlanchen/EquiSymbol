"""Score frozen token predictors with and without a source constraint."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from radial.reading import Reader,ARMS,RELEASE
from radial.constrained import answer
from research.chat_assets import checksum
from research.reading_data import roster,grade
from research.span_data import select,source
from research.sweep import write

OUT=Path("evidence/constrained")


def eligible(tok,row):
    text=row["passage"]
    offsets=tok(text,add_special_tokens=False,return_offsets_mapping=True).offset_mapping
    refs=set(a.strip() for a in row["answers"])
    return any(text[a:offsets[j][1]].strip() in refs for i,(a,_) in enumerate(offsets)
               for j in range(i,min(len(offsets),i+24)))


def collect(tok):
    train=select(tok,"train")
    old=roster(tok,"dev")
    old_dev=select(tok,"dev",excluded=train+old)
    old_td=select(tok,"tydi",excluded=train+old+old_dev,excluded_titles={r["title"] for r in train})
    skip=train+old+old_dev+old_td+roster(tok,"train")
    used={r["passage"] for r in skip}
    ids={r["id"] for r in skip}
    out={}
    for split in ("dev","tydi"):
        rows=[];counts=Counter()
        for row in sorted(source(split),key=lambda r:hashlib.sha256(r["id"].encode()).digest()):
            if row["id"] in ids or row["passage"] in used or (split=="dev" and counts[row["title"]]>=4):continue
            if len(tok.encode(row["passage"],add_special_tokens=False))>256 or len(tok.encode(row["question"],add_special_tokens=False))>64:continue
            rows.append(row);counts[row["title"]]+=1;used.add(row["passage"]);ids.add(row["id"])
            if len(rows)==128:break
        out[split]=rows
    return out


def main():
    torch.set_num_threads(2)
    reader=Reader(device="cuda")
    reader.restore(modes=ARMS)
    panels=collect(reader.tokenizer)
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/"sources.json",{k:[r["id"] for r in v] for k,v in panels.items()})
    for split,rows in panels.items():
        records=[]
        for i,row in enumerate(rows):
            record=dict(id=row["id"],title=row["title"],eligible=eligible(reader.tokenizer,row))
            for mode in (*ARMS,"free"):
                out=answer(reader,row["passage"],row["question"],mode)
                if mode!="free" and out["text"] and out["text"] not in row["passage"]:raise AssertionError("Unaddressed answer")
                record[mode]=out|dict(grade=grade(out["text"],row["answers"]))
            records.append(record)
            if (i+1)%32==0:print(split,i+1,flush=True)
        titles=list(dict.fromkeys(r["title"] for r in records))
        groups=[[i for i,r in enumerate(records) if r["title"]==title] for title in titles]
        draws=np.random.default_rng(1907).integers(0,len(groups),(10000,len(groups)))
        counts=np.asarray(list(map(len,groups)))
        stats={}
        for mode in (*ARMS,"free"):
            a=np.array([r[mode]["grade"] for r in records])
            intervals={}
            for ctrl in ("base","free","fixed","lowrank"):
                b=np.array([r[ctrl]["grade"] for r in records])
                d=np.stack([(a[g]-b[g]).sum(0) for g in groups])
                intervals[ctrl]=np.quantile(d[draws].sum(1)/counts[draws].sum(1)[:,None],[.025,.975],axis=0).T.tolist()
            stats[mode]=dict(exact=int(a[:,0].sum()),f1=float(a[:,1].mean()),intervals=intervals)
        write(OUT/(split+".json"),dict(fit=checksum(RELEASE/"fit.json"),rows=records,articles=len(groups),eligible=sum(r["eligible"] for r in records),summary=stats))
        print(split,{k:(v["exact"],v["f1"]) for k,v in stats.items()},flush=True)


if __name__=="__main__":main()
