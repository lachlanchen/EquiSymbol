"""Compare complete generated answers for two questions per unseen source article."""
import argparse
import gzip
import json
import time

import numpy as np
import torch

from radial.native_chat import restore
from radial.native_decode import generate_cached
from research.native_copy_data import PUBLIC, RUN, WORK, read, reading_request, sha, write
from research.native_transfer import measure
from research.public_qa_score import grade
from research.train_native_copy import chosen_parent


def answers(checkpoint, archive, panel):
    model,tok,receipt=restore(checkpoint)
    lookup={r["key"]:r for r in panel}
    start=time.monotonic()
    frozen=[]
    for case in panel:
        for view in ("original","exchanged"):
            if view=="exchanged" and case["donor"] is None:
                continue
            source=case if view=="original" else lookup[case["donor"]]
            for q in case["questions"]:
                prompt=reading_request(source["passage"],q["question"],case["lang"])
                reply,_=generate_cached(model,tok,[("user",prompt)],None,64)
                frozen.append(dict(key=case["key"],lang=case["lang"],id=q["id"],view=view,source=source["key"],
                    text=reply["text"],stop=reply["stop"],ids=reply["ids"]))
    tmp=archive.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in frozen).encode(),mtime=0))
    tmp.replace(archive)
    return dict(weights=receipt["weights"],answers=sha(archive),rows=len(frozen),seconds=time.monotonic()-start)


def score(archive,panel):
    refs={q["id"]:q["answers"] for r in panel for q in r["questions"]}
    rows=[json.loads(s) for s in gzip.decompress(archive.read_bytes()).splitlines()]
    seen=set()
    grouped={}
    for r in rows:
        addr=(r["key"],r["id"],r["view"])
        if addr in seen:
            raise ValueError("Repeated question")
        seen.add(addr)
        graded=grade(dict(reply=r["text"],stop=r["stop"],task="xquad"),refs[r["id"]])
        grouped.setdefault((r["lang"],r["view"]),{}).setdefault(r["key"],[]).append(graded)
    totals={}
    families={}
    for (lang,view),by_article in grouped.items():
        if any(len(r)!=2 for r in by_article.values()):
            raise ValueError("Each article must have two distinct questions")
        families.setdefault(lang,{})[view]={key:{
            "both":int(all(g["hit"] for g in votes)),
            "exact":sum(g["hit"] for g in votes),
            "f1":sum(g["character_f1"] for g in votes)/2,
        } for key,votes in by_article.items()}
        grp=list(families[lang][view].values())
        totals.setdefault(lang,{})[view]=dict(articles=len(grp),questions=2*len(grp),
            both=sum(r["both"] for r in grp),exact=sum(r["exact"] for r in grp),f1=np.mean([r["f1"] for r in grp]))
    return totals,families


def evaluate():
    torch.set_num_threads(1)
    source=read(PUBLIC/"data.json")
    if sha(WORK/"held.json")!=source["files"]["held.json"]:
        raise ValueError("Held sources changed")
    panel=read(WORK/"held.json")
    parent,pin=chosen_parent()
    fit=read(WORK/"fit.json")
    if fit["parent"]!=pin:
        raise ValueError("Reader parent differs")
    if [r["key"] for r in panel]!=[r["key"] for r in source["cases"]]:
        raise ValueError("Reservation differs")
    for arm,folder,weights in (("parent",parent,pin),("reader",WORK/"terminal",fit["weights"])):
        archive=WORK/(arm+"-answers.jsonl.gz")
        record=WORK/(arm+"-inference.json")
        if not record.exists():
            write(record,answers(folder,archive,panel))
        meta=read(record)
        if sha(archive)!=meta["answers"] or meta["weights"]!=weights or meta["rows"]!=sum(2+2*(r["donor"] is not None) for r in panel):
            raise ValueError("Incomplete output closure")
    results,families={},{}
    for arm in ("parent","reader"):
        results[arm],families[arm]=score(WORK/(arm+"-answers.jsonl.gz"),panel)
    criteria={}
    intervals={}
    for lang in ("en","zh"):
        before,after=[results[arm][lang]["original"] for arm in ("parent","reader")]
        criteria[lang]={name:bool(after[name]>before[name]) for name in ("f1","exact","both")}
        criteria[lang]["source"]=after["exact"]>results["reader"][lang]["exchanged"]["exact"]
        a,b=[families[arm][lang]["original"] for arm in ("parent","reader")]
        keys=sorted(a)
        rng=np.random.default_rng(612125)
        indices=rng.integers(len(keys),size=(10000,len(keys)))
        intervals[lang]={}
        for field in ("f1","exact","both"):
            d=np.array([b[k][field]-a[k][field] for k in keys],dtype=float)
            if field=="exact":
                d/=2
            intervals[lang][field]=np.quantile(d[indices].mean(1),[.025,.975]).tolist()
    transfer=WORK/"reader-transfer.json"
    if not transfer.exists():
        measure(WORK/"terminal",transfer)
    if read(transfer)["weights"]!=fit["weights"]:
        raise ValueError("Transfer evaluated a different reader")
    choice=read(RUN/"dialogue/preferred.json")
    old=RUN/"dialogue"/(choice["preferred"]+"-transfer.json")
    if read(old)["weights"]!=pin:
        raise ValueError("Parent transfer binding differs")
    before=read(old)["totals"]
    after=read(transfer)["totals"]
    retention={k:bool(after[k]["exact"]>=before[k]["exact"]-1) for k in ("duan_full","duan_partial","unseen_font")}
    retention.update({k:bool(after[k]["chrf"]>=before[k]["chrf"]-.02) for k in ("zh-en","en-zh")})
    qualified=all(all(c.values()) for c in criteria.values()) and all(retention.values())
    write(WORK/"selection.json",dict(qualified=qualified,parent=pin,weights=fit["weights"],metrics=results,
        intervals=intervals,criteria=criteria,retention=retention,reader_transfer=sha(transfer),parent_transfer=sha(old),
        inputs=sha(PUBLIC/"data.json"),fit=sha(WORK/"fit.json"),outputs={a:read(WORK/(a+"-inference.json")) for a in results}))
    print("Native source copy",qualified,results,retention,flush=True)


if __name__=="__main__":
    evaluate()
