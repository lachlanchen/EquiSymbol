"""Reserve pictured tasks and run one paired final comparison after the long fit."""
import argparse
import base64
import fcntl
import gzip
import json
import re
import time
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from research.long_vision_data import RUN, WORK, checksum, digest, image, json_out, key, raw_root
from research.vision_paths import gpu_lock, ilm_root


def reserve():
    from playwright.sync_api import sync_playwright
    from research.formation_views import DATA, FAMILY, FOLDER, LABELS, LOCAL, PUBLIC, edition
    from pathlib import Path
    out = RUN / "review"
    out.mkdir(exist_ok=True)
    marker = out / "reservation.json"
    if marker.exists():
        return
    rows = []
    validation = json.loads((RUN / "development.json").read_bytes())
    prior_ids = {r["group"] for r in validation}
    for name in ("validation", "test", "train"):
        prior_ids.update(json.loads(s)["group"] for s in (WORK / (name+".jsonl")).read_text().splitlines())
    candidates = {}
    for b in pq.ParquetFile(raw_root()/"opus100-en-zh/validation.parquet").iter_batches(batch_size=512):
        for item in b.to_pylist():
            en,zh=(item["translation"][k].strip() for k in ("en","zh"))
            group=digest(en.casefold()+"\n"+zh)
            if group not in prior_ids and 20<=len(en)<=220 and 6<=len(zh)<=140:
                candidates[group]=(en,zh)
    for i,g in enumerate(sorted(candidates,key=lambda k:digest("book-review/"+k))[:64]):
        en,zh=candidates[g]
        prompt,source,answer = ("Translate the pictured sentence into English.",zh,en) if i%2 else ("把图片中的句子翻译成中文。",en,zh)
        rows.append(dict(task="translation",group=g,prompt=prompt,passage=source,answer=answer))
    candidates={}
    records=json.loads((raw_root()/"cmrc2018/cmrc2018_dev.json").read_bytes())
    for doc in records["data"]:
        for para in doc["paragraphs"]:
            p=para["context"]
            g=key(p)
            if g not in prior_ids and 50<=len(p)<=600 and para["qas"]:
                q=para["qas"][0]
                if q["answers"]:
                    candidates.setdefault(g,dict(task="cmrc",group=g,prompt=q["question"]+"\n根据图片中的原文简短回答。",
                                                 passage=p,answer=q["answers"][0]["text"],
                                                 alternatives=sorted({a["text"] for a in q["answers"]})))
    rows.extend(candidates[g] for g in sorted(candidates,key=lambda k:digest("book-review/"+k))[:48])
    excluded=set()
    for path in (DATA/"train.json",DATA/"test.json",FOLDER/"rows.json",
                 WORK/"historical-glyph/natural-formation/test.json"):
        excluded.update(FAMILY(r["head"]) for r in json.loads(path.read_bytes()))
    for name in ("reading","dual"):
        excluded.update(FAMILY(r["head"]) for r in json.loads((PUBLIC/(name+"-sources.json")).read_bytes())["cases"])
    for path in (LOCAL/"queue/reference-books.jsonl",LOCAL/"reference-books/formation-test.jsonl", LOCAL/"intake/reference-books.held.jsonl"):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            excluded.update(FAMILY(h) for h in re.findall("「(.)」",r["prompt"]))
            if r.get("image"):
                excluded.add(FAMILY(r["answer"].split("。")[0]))
    desk={k:v for f in sorted(Path("docs/glyphs/sources").glob("*.json")) for k,v in json.loads(f.read_bytes()).items()}
    candidates={}
    for s in gzip.open(ilm_root()/"datasets/ilm_etym/zh/shuowen.jsonl.gz","rt"):
        r=json.loads(s)
        head=r["char"]
        g=FAMILY(head)
        d=desk.get(head)
        parsed=edition(r)
        if (not parsed or parsed["kind"]!="compound" or g in excluded or not d or d["fit"] is not None
            or not d["forms"] or not d.get("shuowen") or d["shuowen"][0][2]!=r["text"] or len(r["text"])>150):
            continue
        candidates.setdefault(g,dict(head=head,group=g,xu_id=r["id"],labels=[LABELS[int(j)] for j in sorted(d["forms"])],**parsed))
    with sync_playwright() as pl:
        c=pl.chromium.connect_over_cdp("http://127.0.0.1:9478").contexts[0]
        original=next(t for t in c.pages if t.url.startswith("http://127.0.0.1:8182/"))
        t=c.new_page()
        try:
            t.goto("http://127.0.0.1:8182/glyphs/")
            t.locator("#study").wait_for()
            for g in sorted(candidates,key=lambda k:digest("book-review/"+k))[:48]:
                r=candidates[g]
                for task in ("formation","missing"):
                    d=dict(desk[r["head"]])
                    if task=="missing":
                        d.update(origin="", definition="", shuowen=[])
                    encoded=t.evaluate("""async ([head,data])=>{const {page}=await import('/glyphs/desk.mjs');
                       return page({head,data,ink:Uint8Array.from(atob(data.ink),c=>c.charCodeAt(0))}).toDataURL().split(',')[1]}""",[r["head"],d])
                    pic=out/(digest(task+g)+".png")
                    pic.write_bytes(base64.b64decode(encoded,validate=True))
                    answer=(f"「{r['semantic']}」表义，「{r['phonetic']}」表音。" if task=="formation" else "图中没有《说文》释文，无法据此确定构形。")
                    rows.append(dict(r,task=task,path=str(pic),image_sha=checksum(pic),prompt="这页能告诉我哪个构件表义、哪个表音吗？图里有哪些时代的字形？看不到的请说明。",
                                     answer=answer+"图中收录："+ "、".join(r["labels"])+"。"))
        finally:
            t.close()
            original.bring_to_front()
    counts={task:sum(r["task"]==task for r in rows) for task in ("translation","cmrc","formation","missing")}
    if counts!={"translation":64,"cmrc":48,"formation":48,"missing":48}:
        raise ValueError(counts)
    json_out(out/"rows.json",rows)
    json_out(marker,dict(counts=counts, families=len({r["group"] for r in rows}), rows=checksum(out/"rows.json"),
                        data=checksum(RUN/"data.json"), source_code=checksum(Path(__file__)), time=time.time()))


def assess(gpu):
    import gc
    from pathlib import Path
    import torch
    from radial.long_vision import LongVisionChat
    from radial.vision_chat import VisionChat
    from research.train_long_vision import PARENT
    from research.score_formation_views import grade
    out=RUN/"review"
    if (out/"result.json").exists():
        return
    if not json.loads((RUN/"exit.json").read_bytes())["complete"]:
        raise RuntimeError("Training is still in progress")
    seal=json.loads((out/"reservation.json").read_bytes())
    if any((checksum(out/"rows.json")!=seal["rows"],checksum(RUN/"data.json")!=seal["data"],
            checksum(Path(__file__))!=seal["source_code"])):
        raise ValueError("Reserved data or scoring code changed")
    best=json.loads((RUN/"best.json").read_bytes())
    ckpt=RUN/best["directory"]/"model.safetensors"
    epoch=json.loads((ckpt.parent/"state.json").read_bytes())
    if checksum(ckpt)!=epoch["weights"]: raise ValueError("Best checkpoint is incomplete")
    rows=json.loads((out/"rows.json").read_bytes())
    def ngram_f(a,b):
        from collections import Counter
        values=[]
        for n in range(1,7):
            x=Counter(a[i:i+n] for i in range(len(a)-n+1))
            y=Counter(b[i:i+n] for i in range(len(b)-n+1))
            if not y: continue
            hit=sum((x&y).values())
            values.append(5*hit/(4*sum(y.values())+sum(x.values())))
        return np.mean(values).item() if values else float(a==b)
    with gpu_lock().with_name(f"ilm_gpu{gpu}.lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results={}
        for arm in ("stock","initial","selected"):
            if arm=="stock":
                chat=VisionChat("cuda")
                chat.use_shapes(False)
            else:
                chat=LongVisionChat("cuda",PARENT,ckpt if arm=="selected" else None)
            results[arm]=[]
            for r in rows:
                if "image_sha" in r and checksum(Path(r["path"]))!=r["image_sha"]: raise ValueError("Page changed")
                pic=image(r)
                ans=chat.answer(r["prompt"],pic,128)
                pred=ans["text"].strip()
                if r["task"] in ("formation","missing"):
                    flags=grade(r,ans)
                    score=flags["joint"] if r["task"]=="formation" else flags["abstains"]
                elif r["task"]=="cmrc":
                    score=pred in r["alternatives"]
                else:
                    score=ngram_f(pred,r["answer"])
                loss,n=chat.loss(r["prompt"],pic,r["answer"])
                results[arm].append(dict(group=r["group"],task=r["task"],text=pred,stop=ans["stop"],
                                         score=float(score),nats=float(loss),tokens=n))
            json_out(out/(arm+".json"),results[arm])
            del chat
            gc.collect()
            torch.cuda.empty_cache()
    scores={}
    for other in ("stock","initial"):
        scores[other]={}
        for task in seal["counts"]:
            delta=np.array([a["score"]-b["score"] for a,b in zip(results["selected"],results[other]) if a["task"]==task])
            rng=np.random.default_rng(20261211)
            ci=np.quantile(rng.choice(delta,(10000,len(delta))).mean(1),[.025,.975])
            scores[other][task]=dict(difference=float(delta.mean()),ci=ci.tolist())
    decision=all(any(v["ci"][0]>0 for v in tasks.values()) and all(v["difference"]>=-.05 for v in tasks.values())
                 for tasks in scores.values())
    json_out(out/"result.json",dict(reservation=checksum(out/"reservation.json"),checkpoint=epoch["weights"],
                  step=best["step"],eligible_for_review=decision,paired=scores,
                  means={a:{t:float(np.mean([r["score"] for r in judgments if r["task"]==t]))
                            for t in seal["counts"]} for a,judgments in results.items()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("reserve","assess"))
    parser.add_argument("--gpu",type=int,default=1)
    args=parser.parse_args()
    reserve() if args.action=="reserve" else assess(args.gpu)
