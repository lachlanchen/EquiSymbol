"""Join blinded readings to frozen page outputs and publish a checked adapter."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil

from research.chat_assets import checksum
from research.vision_data import WORK, atom, digest, write_manifest
from research.vision_formation_pages import PRIVATE as OLD, PUBLIC as OLD_PUBLIC
from research.vision_grounded_data import CMRC, LOCAL, OUT, PARENT, RUN, STAGE, load
from research.vision_paths import gpu_lock, ilm_root
from research.vision_reference_books import OUT as PRIOR

GRADES={"whole","partial","wrong","declined"}


def retained_votes():
    historical=load(OLD/"outputs.json")
    old=load(OLD_PUBLIC/"meaning.json")
    if checksum(OLD/"outputs.json")!=load(OLD_PUBLIC/"freeze.json")["outputs"] or checksum(OLD_PUBLIC/"freeze.json")!=old["freeze"]:
        raise ValueError("Original ballot or predictions changed")
    grades={}
    for i,r in enumerate(historical):
        vote=old["ballot"][old["addresses"][r["arm"]][i//3]]
        grades[r["head"],r["text"],r["stop"]]=vote
    return grades


def packet():
    old=retained_votes()
    cards=load(RUN/"cards.json")
    new=[c for c in cards if (c["head"],c["reply"],c["stop"]) not in old]
    atom(RUN/"new-cards.json",new)
    print(len(new),"new blinded answers,",len(cards)-len(new),"identical visible answers with existing votes")


def decide():
    prep=load(OUT/"preparation.json")
    seal=load(OUT/"freeze.json")
    if checksum(OUT/"preparation.json")!=seal["preparation"] or any(checksum(RUN/f)!=key for f,key in seal["files"].items()):
        raise ValueError("Native outputs changed")
    previous=retained_votes()
    ballot=load(RUN/"new-ballot.json")
    cards=load(RUN/"cards.json")
    mapping=load(RUN/"map.json")
    new=load(RUN/"new-cards.json")
    if set(ballot)!={r["ticket"] for r in new} or not set(ballot.values())<=GRADES:
        raise ValueError("Inconsistent ballot")
    grades={}
    for r in cards:
        ticket=r["ticket"]
        grade=previous.get((r["head"],r["reply"],r["stop"]),ballot.get(ticket))
        if grade not in GRADES or (grade=="whole" and r["stop"]!="eos"):
            raise ValueError("Incomplete or invalid grade")
        grades[ticket]=grade
    counts={name:{arm:dict(Counter(grades[k] for k in keys)) for arm,keys in m.items()} for name,m in mapping.items()}
    baseline=load(OLD_PUBLIC/"meaning.json")["counts"]
    if any(counts["parent"][arm].get(g,0)!=n for arm,c in baseline.items() for g,n in c.items()):
        raise ValueError("Original grades did not reproduce")
    movements={}
    for arm in mapping["parent"]:
        old=[grades[t] for t in mapping["parent"][arm]]
        upd=[grades[t] for t in mapping["candidate"][arm]]
        movements[arm]=dict(gains=sum(b=="whole" and a!="whole" for a,b in zip(old,upd)),
                            losses=sum(a=="whole" and b!="whole" for a,b in zip(old,upd)))
    atom(OUT/"meaning.json",dict(freeze=checksum(OUT/"freeze.json"),all_cards=checksum(RUN/"cards.json"),
        new_packet=checksum(RUN/"new-cards.json"),transferred=len(cards)-len(new),new=len(new),
        ballot=ballot,counts=counts,paired=movements,addresses=mapping))
    q=load(OUT/"articles.json")
    sr=STAGE/"evidence/multimodal/rounds"/prep["train"]["sha256"]/"result.json"
    if checksum(sr)!=seal["fit"]:
        raise ValueError("Staged training receipt changed")
    training=load(sr)
    a=load(RUN/"candidate-retention.json")["scores"]
    b=load(Path("evidence/multimodal/retention/book.json"))["scores"]
    before=load(PRIOR/"decision.json")["metrics"]["parent"]["previous_book_bits"]
    after=load(RUN/"candidate-outputs.json")["previous_book_bits"]
    gates=dict(original_development=training["decision"]["accepted"],general_numeric=a["dev"]["numeric_both"]>=15,
        general_reading=a["dev"]["xquad_f1"]>=b["dev"]["xquad_f1"]-.03,prior_book=after<=before+.25,
        pictured_article=q["difference"]>0,exchanged_article=q["candidate"]["declined"]>=q["parent"]["declined"],
        formation=counts["candidate"]["page"].get("whole",0)>=counts["parent"]["page"].get("whole",0))
    result=dict(parent=PARENT,candidate=seal["candidate"],fit=seal["fit"],preparation=seal["preparation"],
        freeze=checksum(OUT/"freeze.json"),article_scores=checksum(OUT/"articles.json"),review=checksum(OUT/"meaning.json"),
        gates=gates,accepted=all(gates.values()),retention=dict(parent=b,candidate=a),
        previous_book_bits=[before,after],original_rule=training["decision"])
    atom(OUT/"decision.json",result)
    return result,training


def protect_articles():
    from research.vision_reference_books import normalize
    qa=load(ilm_root()/"data/raw/cmrc2018/cmrc2018_dev.json")
    titles={q["id"]:a["title"] for a in qa["data"] for p in a["paragraphs"] for q in p["qas"]}
    reserved=[]
    for file,receipt,field in (("articles.json","preparation.json","held_sha"),("natural.json","natural-sources.json","data")):
        if checksum(RUN/file)!=load(OUT/receipt)[field]:
            raise ValueError("Article reservation differs")
        for row in load(RUN/file):
            title=normalize(titles[row["address"]])
            if digest(("cmrc/"+title).encode())!=row["group"]:
                raise ValueError("Original article family differs")
            family=digest(("declared-family/cmrc/"+title).encode())
            question=row["prompt"].removeprefix(CMRC)
            reserved.append(dict(task="new_material",group=family,prompt=question,image=row["image"]))
            reserved.extend(dict(task="new_material",group=family,prompt=q) for q in (question,CMRC+question))
    return write_manifest(WORK/"intake/grounded-evaluation.held.jsonl",reserved)


def publish():
    result,training=decide()
    key=training["bindings"]["train"]
    stage_work=LOCAL/"rounds"/key
    src=stage_work/"candidate.safetensors"
    live=Path("models/vision-chat/adapter.safetensors")
    if checksum(src)!=result["candidate"] or checksum(live) not in (PARENT,result["candidate"]):
        raise ValueError("The fitted candidate or predecessor changed")
    protect_articles()
    if result["accepted"]:
        target=live
    else:
        target=live.parent/"controls/grounded-pages.safetensors"
    temp=target.with_suffix(".publishing")
    shutil.copyfile(src,temp)
    temp.replace(target)
    training["decision"]={**training["decision"],"original_rule":training["decision"]["accepted"],
                          "accepted":result["accepted"],"grounded_pages":result["gates"]}
    training["extended_assessment"]=checksum(OUT/"decision.json")
    atom(Path("evidence/multimodal/rounds")/key/"result.json",training)
    for a,b in ((stage_work,WORK/"rounds"/key),(LOCAL/"intake/grounded-pages.held.jsonl",WORK/"intake/grounded-pages.held.jsonl"),
                (LOCAL/"queue/grounded-pages.jsonl",WORK/"queue/grounded-pages.jsonl")):
        if b.exists() and a.resolve()!=b.resolve():
            raise ValueError("Occupied delivery address")
        if not b.exists():
            b.symlink_to(a.resolve())
    print(json.dumps(dict(gates=result["gates"],accepted=result["accepted"],live=checksum(live))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("operation",choices=["packet","decision","publish"])
    op=p.parse_args().operation
    if op=="packet":
        packet()
    elif op=="decision":
        print(decide()[0]["gates"])
    else:
        with gpu_lock().open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            publish()
