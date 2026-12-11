"""Grade independent, masked source abstentions and verify free-answer retention."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np

from research.chat_assets import checksum
from research.vision_data import WORK,atom,digest,write_manifest
from research.vision_formation_pages import PRIVATE as OLD
from research.vision_grounded_data import CMRC,OUT as FIRST,PARENT,RUN,load,normalize
from research.vision_paths import gpu_lock,ilm_root
from research.vision_retention_data import comparison
from research.vision_retention_score import BOOK
from research.vision_page_evidence import CONFIG,PRIVATE,PUBLIC


def sources(public=PUBLIC,private=PRIVATE,config=CONFIG):
    freeze=load(public/"freeze.json")
    for f,key in freeze["files"].items():
        if checksum(private/f)!=key:raise ValueError("A frozen reply ledger changed")
    reg=load(public/"reservation.json")
    if checksum(private/"test.json")!=reg["files"]["test"] or checksum(config)!=freeze["config"]:
        raise ValueError("Test or model digest changed")
    cases=load(private/"test.json")
    systems={name:load(private/(name+"-answers.json")) for name in ("parent","fitted")}
    return cases,systems


def ticket(r,a):
    return digest(json.dumps([r["address"],a["text"],a["stop"]],ensure_ascii=False).encode())[:16]


def mask(public=PUBLIC,private=PRIVATE,config=CONFIG):
    cases,systems=sources(public,private,config)
    cards={}
    for answers in systems.values():
        for r,o in zip(cases,answers,strict=True):
            a=o["arms"]["exchanged"]
            if (r["group"],r["donor"])!=(o["group"],a["source"]):raise ValueError("Donor differs")
            k=ticket(r,a)
            cards[k]=dict(ticket=k,question=r["prompt"].split("\n")[-1],reply=a["text"],stop=a["stop"])
    atom(private/"cards.json",[cards[k] for k in sorted(cards)])
    print(len(cards),"masked wrong-page answers")


def decisions(public=PUBLIC,private=PRIVATE,config=CONFIG):
    cases,systems=sources(public,private,config)
    ballot=load(private/"ballot.json")
    if set(ballot)!={r["ticket"] for r in load(private/"cards.json")} or not set(ballot.values())<={0,1}:
        raise ValueError("Review incomplete")
    tables={}
    for name,answers in systems.items():
        outcomes=[]
        for r,o in zip(cases,answers,strict=True):
            a,b=o["arms"]["page"],o["arms"]["exchanged"]
            if (r["address"],r["image"],r["donor"])!=(o["address"],a["source"],b["source"]):
                raise ValueError("Question or image differs")
            f,exact=comparison(a["text"],r["answers"],"zh")
            decline=ballot[ticket(r,b)]
            outcomes.append(dict(group=r["group"],address=r["address"],f1=f,exact=exact,decline=decline,
                joint=int(bool(exact and decline)),actual=digest(a["text"].encode()),swapped=digest(b["text"].encode()),
                vote=ticket(r,b),routes=[z.get("evidence",{}).get("selected","parent") for z in (a,b)]))
        tables[name]=dict(f1=mean(r["f1"] for r in outcomes),**{k:sum(r[k] for r in outcomes) for k in ("exact","joint","decline")},rows=outcomes)
    p,c=tables["parent"],tables["fitted"]
    rng=np.random.default_rng(20261220)
    indices=rng.integers(0,len(cases),(10000,len(cases)))
    contrasts={}
    for k in ("f1","exact","joint","decline"):
        values=np.array([b[k]-a[k] for a,b in zip(p["rows"],c["rows"])])
        contrasts[k]=dict(delta=float(values.mean()),ci=np.quantile(values[indices].mean(1),[.025,.975]).tolist(),
                          gains=int((values>0).sum()),losses=int((values<0).sum()))

    # Reuse a prior meaning vote only when the head, input, text, token IDs and end condition match.
    mappings=load(RUN/"map.json")
    oldcards=load(RUN/"cards.json"); grades=load(FIRST/"meaning.json")["ballot"]
    from research.vision_grounded_release import retained_votes
    earlier=retained_votes()
    full_grades={r["ticket"]:earlier.get((r["head"],r["reply"],r["stop"]),grades.get(r["ticket"])) for r in oldcards}
    lookup={}
    for name in ("parent","candidate"):
        books=load(RUN/(name+"-outputs.json"))["books"]
        for i,r in enumerate(books):
            if r["arm"]!="page":continue
            key=(r["head"],r["input"],r["text"],tuple(r["ids"]),r["stop"])
            grade=full_grades[mappings[name]["page"][i//3]]
            if key in lookup and lookup[key]!=grade:raise ValueError("Duplicate ballot disagreement")
            lookup[key]=grade
    book=[]
    for r in load(private/"book-answers.json"):
        o=r["output"]
        key=(r["head"],r["input"],o["text"],tuple(o["ids"]),o["stop"])
        book.append(dict(head=r["head"],source=r["input"],grade=lookup[key],route=o["evidence"]["selected"]))
    if len(book)!=24:raise ValueError("Incomplete book ledger")
    book_counts=dict(Counter(r["grade"] for r in book))
    v=load(private/"visual.json")
    vp=[int(sum(r[s] for r in v)) for s in ("before","after")]
    printed=[load(path)["mean_chrf"] for path in (WORK/"rounds"/BOOK/"printed-development-after.json",private/"printed.json")]
    orig=load(Path("evidence/multimodal/retention/book.json")); new=load(private/"text.json")
    same=sum((a["id"],a["lang"],a["output"]["ids"],a["output"]["stop"])==
             (b["id"],b["lang"],b["output"]["ids"],b["output"]["stop"]) for a,b in zip(orig["rows"],new["rows"],strict=True))
    if len(orig["rows"])!=160:raise ValueError("Incorrect text coverage")
    gates=dict(joint_gain=c["joint"]-p["joint"]>=3,lower_positive=contrasts["joint"]["ci"][0]>0,
              matched_exact=c["exact"]>=p["exact"],matched_f1=c["f1"]>=p["f1"]-.02,
              book=book_counts.get("whole",0)>=11,visual=vp[1]>=vp[0]-1,translation=printed[1]>=printed[0]-.03,
              text=same==160)
    additional_equal=None
    if (private/"book-check.json").exists():
        prior,latest=[load(private/(name+"-additional.json")) for name in ("parent","fitted")]
        additional_equal=sum((a["group"],a["input"],a["output"]["ids"],a["output"]["stop"])==
                             (b["group"],b["input"],b["output"]["ids"],b["output"]["stop"]) for a,b in zip(prior,latest,strict=True))
        if len(prior)!=16:raise ValueError("Wrong additional book cohort")
        gates["additional_books"]=additional_equal>=15
    accepted=all(gates.values())
    outcome=dict(accepted=accepted,additional_book_equal=additional_equal,gates=gates,freeze=checksum(public/"freeze.json"),fit=checksum(public/"fit.json"),
        sources=checksum(public/"reservation.json"),ballot=ballot,packet=checksum(private/"cards.json"),
        articles=tables,paired=contrasts,book_counts=book_counts,books=book,chart_science=vp,
        printed_f2=printed,text_equal=same,text_total=160,timings=load(public/"freeze.json")["timings"])
    atom(public/"decision.json",outcome)
    print(json.dumps({k:outcome[k] for k in ("accepted","gates","paired","book_counts","chart_science","printed_f2","text_equal")},ensure_ascii=False))
    return outcome


def release(public=PUBLIC,private=PRIVATE,config=CONFIG):
    outcome=decisions(public,private,config)
    if checksum(Path("models/vision-chat/adapter.safetensors"))!=PARENT:
        raise ValueError("Serving parent changed")
    if outcome["accepted"]:
        atom(Path("models/vision-chat/page-evidence.json"),dict(parent=PARENT,config=checksum(config),config_file=config.name,
             decision=checksum(public/"decision.json")))
    cases,_=sources(public,private,config)
    qa=load(ilm_root()/"data/raw/cmrc2018/cmrc2018_dev.json")
    titles={q["id"]:normalize(a["title"]) for a in qa["data"] for p in a["paragraphs"] for q in p["qas"]}
    held=[]
    for r in cases:
        group=digest(("declared-family/cmrc/"+titles[r["address"]]).encode())
        question=r["prompt"].removeprefix(CMRC)
        held.extend([dict(task="new_material",group=group,prompt=question,image=r["image"]),
                     dict(task="new_material",group=group,prompt=question),
                     dict(task="new_material",group=group,prompt=CMRC+question)])
    write_manifest(WORK/"intake"/(public.name+"-held.held.jsonl"),held)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["mask","decision","publish"])
    p.add_argument("--utility",action="store_true")
    opts=p.parse_args()
    if opts.utility:
        from research import vision_page_utility as study
        params=(study.PUBLIC,study.PRIVATE,study.CONFIG)
    else:
        params=(PUBLIC,PRIVATE,CONFIG)
    action=opts.action
    if action=="mask":mask(*params)
    elif action=="decision":decisions(*params)
    else:
        with gpu_lock().open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            release(*params)
