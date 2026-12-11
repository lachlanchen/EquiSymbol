"""Final free-answer retention check on source-disjoint chart and science pictures."""
import argparse
import fcntl
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from research.long_vision_data import RUN, WORK, checksum, digest, json_out
from research.vision_paths import gpu_lock

OUT=RUN/"retention"


def physical(raw):
    with Image.open(io.BytesIO(raw)) as im:
        rgb=im.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode()+b"\0"+rgb.tobytes()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True)
    used=set()
    for name in ("train","validation","test"):
        for s in (WORK/(name+".jsonl")).read_text().splitlines():
            r=json.loads(s)
            if r["task"] in ("chart","science"): used.add(r["image"])
    excluded={physical((WORK/"images"/k).read_bytes()) for k in used}
    panel=[]
    files={}
    for task in ("chart","science"):
        paths=sorted((WORK/task).glob("val*.parquet"))
        unique={}
        for path in paths:
            files[path.name]=checksum(path)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
                for r in batch.to_pylist():
                    if not r.get("image") or not r["image"]["bytes"]: continue
                    b=r["image"]["bytes"]
                    ident=physical(b)
                    if ident in excluded or ident in unique: continue
                    if task=="science":
                        options=[f"{chr(65+i)}. {opt}" for i,opt in enumerate(r["choices"])]
                        prompt="\n".join(s for s in [r.get("hint"),r["question"],*options,"Answer with the letter only."] if s)
                        answers=[chr(65+r["answer"])]
                    else:
                        prompt=r["query"]+"\nGive a short answer."
                        answers=r["label"]
                    unique[ident]=(prompt,answers,hashlib.sha256(b).hexdigest())
        selected=sorted(unique,key=lambda ident:digest("retention-long-v1/"+ident))[:64]
        if len(selected)!=64: raise ValueError(task)
        needed={unique[k][2] for k in selected}
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16,columns=["image"]):
                for r in batch.to_pylist():
                    if not r["image"]: continue
                    raw=r["image"]["bytes"]
                    addr=hashlib.sha256(raw).hexdigest()
                    if addr in needed:
                        (OUT/addr).write_bytes(raw);needed.remove(addr)
        if needed: raise ValueError("Incomplete picture set")
        for k in selected:
            prompt,answers,addr=unique[k]
            panel.append(dict(task=task,group=k,image=addr,prompt=prompt,answers=answers))
        excluded.update(selected)
    json_out(OUT/"rows.json",panel)
    json_out(OUT/"seal.json",dict(counts=dict(chart=64,science=64), excluded_old_image_addresses=len(used),
                                rows=checksum(OUT/"rows.json"),source=checksum(Path(__file__)),files=files,
                                public_training_data=checksum(RUN/"data.json")))


def equivalent(text, ref):
    norm=lambda s:" ".join(s.strip().casefold().split())
    return norm(text)==norm(ref)


def assess():
    import gc
    import torch
    from radial.long_vision import LongVisionChat
    from radial.vision_chat import VisionChat
    from research.train_long_vision import PARENT
    seal=json.loads((OUT/"seal.json").read_bytes())
    if checksum(OUT/"rows.json")!=seal["rows"] or checksum(Path(__file__))!=seal["source"]: raise ValueError("Retention seal changed")
    terminal=json.loads((RUN/"review/result.json").read_bytes())
    step=terminal["step"];weights=RUN/f"step-{step:08d}"/"model.safetensors"
    if checksum(weights)!=terminal["checkpoint"]: raise ValueError("Final selected weights differ")
    rows=json.loads((OUT/"rows.json").read_bytes())
    all_hits={}
    with gpu_lock().with_name("ilm_gpu1.lock").open("a") as handle, torch.inference_mode():
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in ("stock","initial","selected"):
            if arm=="stock":
                chat=VisionChat("cuda");chat.use_shapes(False)
            else:
                chat=LongVisionChat("cuda",PARENT,weights if arm=="selected" else None)
            answers=[]
            for r in rows:
                p=OUT/r["image"]
                if checksum(p)!=r["image"]: raise ValueError("Retention image changed")
                with Image.open(p) as im:
                    output=chat.answer(r["prompt"],im.convert("RGB"),64)
                hit=any(equivalent(output["text"],ref) for ref in r["answers"])
                answers.append(dict(task=r["task"],group=r["group"],text=output["text"],stop=output["stop"],exact=hit))
            json_out(OUT/(arm+".json"),answers)
            all_hits[arm]=np.array([int(r["exact"]) for r in answers]).reshape(2,64)
            del chat
            gc.collect();torch.cuda.empty_cache()
    paired={}
    for arm in ("stock","initial"):
        paired[arm]={}
        for i,t in enumerate(("chart","science")):
            delta=all_hits["selected"][i]-all_hits[arm][i]
            ci=np.quantile(np.random.default_rng(20261211).choice(delta,(10000,64)).mean(1),[.025,.975])
            paired[arm][t]=dict(difference=float(delta.mean()),interval=ci.tolist())
    json_out(OUT/"result.json",dict(parent_result=checksum(RUN/"review/result.json"),seal=checksum(OUT/"seal.json"),
             hits={k:dict(zip(["chart","science"],v.sum(1).tolist())) for k,v in all_hits.items()},
             paired=paired,eligible=terminal["eligible_for_review"] and all(v["difference"]>=-.05 for a in paired.values() for v in a.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","assess"])
    args=p.parse_args()
    if args.action=="prepare" and not (OUT/"seal.json").exists(): prepare()
    elif args.action=="assess" and not (OUT/"result.json").exists(): assess()
