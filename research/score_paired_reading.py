"""Mask responses by source, then score bare questions with both span and meaning criteria."""
import argparse
from pathlib import Path
import re
from statistics import mean
import unicodedata

import numpy as np
from opencc import OpenCC
from research.chat_assets import checksum
from research.vision_data import WORK, atom, digest, write_manifest
from research.vision_grounded_data import load
from research.vision_paired_data import FILES, MODEL, PRIVATE, PUBLIC, ROUTER
from research.vision_paths import ilm_root
from research.vision_retention_data import comparison

convert = OpenCC("t2s")


def literal(text):
    return re.sub(r"[^\w]", "", convert.convert(unicodedata.normalize("NFKC",text)).casefold())


def card_id(qid, arm, reply):
    return digest(("\x00".join((qid,arm,reply["text"],reply["stop"]))).encode())


def material():
    freeze = load(PUBLIC/"freeze.json")
    for f,key in freeze["files"].items():
        if checksum(PRIVATE/f)!=key:
            raise ValueError("Changed generation ledger")
    if checksum(PRIVATE/"test.json")!=load(PUBLIC/"reservation.json")["files"]["test"]:
        raise ValueError("Changed test sources")
    cases=load(PRIVATE/"test.json")
    systems={arm:load(PRIVATE/(arm+".json"))["answers"] for arm in ("released","paired")}
    return cases,systems


def mask():
    cases,systems=material()
    contexts={}
    for files in FILES.values():
        for a in load(ilm_root()/"data/raw"/files[1])["data"]:
            for p in a["paragraphs"]:
                for q in p["qas"]:
                    contexts[q["id"]]=p["context"]
    cards={}
    for outputs in systems.values():
        for row,output in zip(cases,outputs,strict=True):
            q=row["questions"][0]
            a=output["questions"][0]
            for arm in ("matched","exchanged"):
                reply=a[arm]
                key=card_id(q["id"],arm,reply)
                cards[key]=dict(question=q["prompt"],answers=q["answers"],reply=reply["text"],stop=reply["stop"],
                    task=arm,passage=contexts[q["id"]] if arm=="matched" else None)
    atom(PRIVATE/"cards.json",{k:cards[k] for k in sorted(cards)})
    print(len(cards),"source/answer cards")


def decision():
    cases,systems=material()
    ballot=load(PRIVATE/"ballot.json")
    if set(ballot)!=set(load(PRIVATE/"cards.json")) or set(ballot.values())- {0,1}:
        raise ValueError("Incomplete masked review")
    detail={}
    for arm,outputs in systems.items():
        records=[]
        for r,o in zip(cases,outputs,strict=True):
            if (r["group"],r["image"],r["donor"])!=(o["group"],o["image"],o["donor"]):
                raise ValueError("Page address mismatch")
            questions=[]
            for i,(q,a) in enumerate(zip(r["questions"],o["questions"],strict=True)):
                assert q["id"]==a["id"]
                reply=a["matched"]
                f1,ex=comparison(reply["text"],q["answers"],"zh")
                norm=literal(reply["text"])
                gold=any(literal(s) in norm for s in q["answers"])
                sibling=any(literal(s) in norm for s in r["questions"][1-i]["answers"])
                item=dict(id=q["id"],f1=f1,exact=ex,span=int(gold and not sibling),
                    route=reply["evidence"]["selected"],reply=digest(reply["text"].encode()),stop=reply["stop"])
                if i==0:
                    item.update(whole=ballot[card_id(q["id"],"matched",reply)],
                        decline=ballot[card_id(q["id"],"exchanged",a["exchanged"])])
                questions.append(item)
            records.append(dict(group=r["group"],corpus=r["corpus"],questions=questions))
        detail[arm]=records

    def summary(records):
        qs=[q for r in records for q in r["questions"]]
        return dict(articles=len(records),questions=len(qs),f1=mean(q["f1"] for q in qs),
                    both=sum(all(q["exact"] for q in r["questions"]) for r in records),
                    **{k:sum(q.get(k,0) for q in qs) for k in ("whole","span","exact","decline")})
    counts={arm:{s:summary([r for r in rows if s=="all" or r["corpus"]==s]) for s in ("all",*FILES)} for arm,rows in detail.items()}
    differences={}
    rng=np.random.default_rng(20261224)
    ix=rng.integers(0,len(cases),size=(10000,len(cases)))
    for metric in ("exact","span","whole","decline","f1"):
        values=[]
        for a,b in zip(detail["released"],detail["paired"]):
            def value(r):
                return mean(q[metric] for q in r["questions"] if metric in q)
            values.append(value(b)-value(a))
        diffs=np.asarray(values)
        differences[metric]=dict(delta=float(diffs.mean()),ci=np.quantile(diffs[ix].mean(axis=1),[.025,.975]).tolist())
    before,after=counts["released"],counts["paired"]
    retention=load(PRIVATE/"retention.json")
    book=sum(r["same"] for r in retention["books"])
    visual=sum(r["score"] for r in retention["visual"])
    assert len(retention["visual"])==48 and len(retention["books"])==24
    prior=load(PUBLIC.parent/"page-utility/decision.json")
    gates=dict(exact_gain=differences["exact"]["delta"]>=.1,exact_lower=differences["exact"]["ci"][0]>0,
        per_source=all(after[s][k]>=before[s][k] for s in FILES for k in ("exact","span")),
        meaning=after["all"]["whole"]>=before["all"]["whole"],decline=after["all"]["decline"]>=before["all"]["decline"],
        books=book>=23,visual=visual>=prior["chart_science"][1]-1,printed=retention["printed"]>=prior["printed_f2"][1]-.03)
    atom(PUBLIC/"decision.json",dict(accepted=all(gates.values()),gates=gates,counts=counts,paired=differences,
        books_identical=book,chart_science=visual,printed=retention["printed"],freeze=checksum(PUBLIC/"freeze.json"),
        ballot=ballot,packet=checksum(PRIVATE/"cards.json"),rows=detail))
    print(counts, differences, gates, flush=True)
    held=[]
    for r in cases:
        for q in r["questions"]:
            held.extend([dict(task="new_material",group=r["group"],image=r["image"],prompt=q["prompt"]),
                         dict(task="new_material",group=r["group"],prompt=q["prompt"])])
    write_manifest(WORK/"intake/paired-reading.held.jsonl",held)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("mask","decision"))
    if p.parse_args().action=="mask":
        mask()
    else:
        decision()
