"""Verify stopped output text from original token IDs and independently recount tasks."""
import csv
import gzip
import io
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

from research.public_qa_data import RAW, sha, write
from research.table_reasoning_data import ROOT as TABLE
from research.vision_bridge_data import LOCAL, OUT, read


def minutes(s):
    h, m = s.split(":")[:2]
    return 60*int(h)+int(m)


def original_time_answers(cases=None, previously_used=None):
    if cases is None:
        cases = read(LOCAL/"bus.json")
    if previously_used is None:
        previously_used = read(TABLE/"test-bus.json")
    trips = {r[2] for case in cases for r in case["times"]}
    seen_before = {row[2] for c in previously_used for row in c["times"]}
    assert not seen_before & trips and len(trips)==5*len(cases)
    stops = defaultdict(list)
    with ZipFile(TABLE/"archived.zip") as z, z.open("stop_times.txt") as f:
        for event in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            if event["trip_id"] in trips:
                stops[event["trip_id"]].append(event)
    gold = {}
    for c in cases:
        schedule = []
        for dep, arr, key in c["times"]:
            ordered = sorted(stops[key],key=lambda e:int(e["stop_sequence"]))
            lo, hi = ordered[0], ordered[-1]
            assert (lo["departure_time"], hi["arrival_time"])==(dep+":00",arr+":00")
            assert lo["pickup_type"]!="1" and hi["drop_off_type"]!="1"
            schedule.append((minutes(dep), dep, arr))
        gap=int(re.search(r"至少 (\d+) 分钟",c["questions"][0])[1])
        for turn, txt in enumerate(c["questions"]):
            at=minutes(re.search(r"\d\d:\d\d",txt)[0])
            _, dep, arr=min(t for t in schedule if t[0]>=at+gap)
            gold[c["id"],turn]=[dep,arr]
            assert c["answers"][turn]==dep+" → "+arr
    return gold


def main():
    frozen, result = read(OUT/"freeze.json"),read(OUT/"result.json")
    assert sha(OUT/"freeze.json")==result["freeze"]
    tokenizer=AutoTokenizer.from_pretrained(".local/multimodal/base",local_files_only=True)
    stops=set(read(Path(".local/multimodal/base/generation_config.json"))["eos_token_id"])
    math=read(TABLE/"test1k.json")
    xquad={q["id"]:q["answers"] for article in read(RAW/"xquad.zh.json")["data"]
           for passage in article["paragraphs"] for q in passage["qas"]}
    import string
    def normalized(s):
        return " ".join(re.sub(r"\b(the|an|a)\b"," ",s.lower().translate(str.maketrans("","",string.punctuation))).split())
    bus=original_time_answers()
    count=0
    grade_summary={}
    witnesses={}
    raw={}
    fit=read(OUT/"fit.json")
    for arm, receipt in frozen["arms"].items():
        archive=OUT/(arm+".json.gz")
        assert sha(archive)==receipt["sha256"]
        out=json.loads(gzip.decompress(archive.read_bytes()))
        raw[arm]=out
        observed={}
        grades=defaultdict(list)
        for name,records in out.items():
            flags=[]
            sources=read(LOCAL/(("bus" if name.startswith("bus") else name)+".json"))
            for i,(rec,source) in enumerate(zip(records,sources,strict=True)):
                assert (rec["id"],rec["page"])==(source["id"],source["page"])
                key=rec["id"]
                ids=rec["ids"]
                ended=ids[-1] in stops
                assert not (stops & set(ids[:-1]))
                assert ended==(rec["stop"]=="eos")
                assert ended or len(ids)==(64 if name=="reading" else 512)
                text=tokenizer.decode(ids,skip_special_tokens=True).strip()
                assert text==rec["reply"]
                if name=="math":
                    numbers=re.findall(r"-?[0-9]+(?:\.[0-9]+)?",text.replace(",",""))
                    match=bool(numbers and Decimal(numbers[-1])==Decimal(math[key]["answer"].replace(",","")))
                    grades[str(math[key]["grade"])].append(ended and match)
                elif name=="reading":
                    match=any(normalized(text)==normalized(a["text"]) for a in xquad[key.split("/")[1]])
                else:
                    times=list(dict.fromkeys(re.findall(r"(?<!\d)\d{1,2}:\d\d(?!\d)",text.replace("：",":"))))
                    match=times==bus[key, int(name=="bus_second")]
                flags.append(ended and match)
                count+=1
            observed[name]=flags
        observed["bus"]=[a and b for a,b in zip(observed["bus_first"],observed["bus_second"],strict=True)]
        assert observed==result["per_case"][arm]
        grade_summary[arm]={k:[sum(v),len(v)] for k,v in sorted(grades.items())}
    for task in ("math","reading","bus"):
        ref=read(LOCAL/(task+".json"))
        for relation in ("gain","loss"):
            i=next((i for i,(a,b) in enumerate(zip(result["per_case"]["bridge"][task],result["per_case"]["previous"][task],strict=True))
                    if (a,b)==((True,False) if relation=="gain" else (False,True))),None)
            if i is None:
                witnesses[task+"_"+relation]=None
                continue
            c=ref[i];streams=["bus_first","bus_second"] if task=="bus" else [task]
            file=TABLE/"pages"/(c["page"]+".png")
            assert sha(file)==c["page"]
            pack=OUT/"examples";pack.mkdir(exist_ok=True)
            (pack/(c["page"]+".png")).write_bytes(file.read_bytes())
            witnesses[task+"_"+relation]=dict(id=c["id"],page=c["page"],question=c.get("question",c.get("questions")),
                answer=c.get("answer",c.get("answers")),replies={a:[raw[a][s][i]["reply"] for s in streams] for a in raw})
    ck=LOCAL/"bridge.safetensors"
    with safe_open(str(ck),framework="np") as z:
        sizes={k:int(np.prod(z.get_slice(k).get_shape())) for k in z.keys()}
    assert sizes==fit["parameters"] and sha(ck)==fit["checkpoint"]
    write(OUT/"examples.json",witnesses)
    write(OUT/"audit.json",dict(freeze=sha(OUT/"freeze.json"),result=sha(OUT/"result.json"),vote_streams_verified=count,
           physical_trips=len(bus)*5//2,publisher_numeric_questions=len(raw["bridge"]["math"]),
           by_school_grade=grade_summary,first_disagreements=sha(OUT/"examples.json"),
           trainable_parameters=sum(sizes.values()),parameter_file_bytes=ck.stat().st_size))

if __name__=="__main__":
    main()
