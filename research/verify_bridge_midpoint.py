"""Recount all four midpoint arms from raw token IDs and original reference sources."""
import gzip
import json
import re
import string
from decimal import Decimal
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from research.public_qa_data import RAW, sha, write
from research.table_reasoning_data import ROOT as TABLE
from research.verify_vision_bridge import original_time_answers
from research.vision_bridge_data import cohort, read
from research.vision_bridge_midpoint import OUT, LOCAL, ARMS, sources


def main():
    held = sources()
    score=read(OUT/"result.json")
    frozen=read(OUT/"freeze.json")
    assert sha(OUT/"freeze.json")==score["freeze"]
    keys=original_time_answers(held["bus"],read(TABLE/"test-bus.json")+cohort("bus"))
    original=read(TABLE/"test1k.json")
    spans={q["id"]:[a["text"] for a in q["answers"]] for d in read(RAW/"xquad.zh.json")["data"]
           for p in d["paragraphs"] for q in p["qas"]}
    tok=AutoTokenizer.from_pretrained(".local/multimodal/base",local_files_only=True)
    stops=set(read(Path(".local/multimodal/base/generation_config.json"))["eos_token_id"])
    def normalize(s):
        return " ".join(re.sub(r"\b(a|the|an)\b"," ",s.lower().translate(str.maketrans("","",string.punctuation))).split())
    hits, sample = {}, {}
    outputs=0
    for arm in ARMS:
        p=OUT/(arm+".json.gz")
        assert sha(p)==frozen["arms"][arm]["sha256"]
        arr=json.loads(gzip.decompress(p.read_bytes()))
        flags={}
        for k,rows in arr.items():
            flags[k]=[]
            for c,r in zip(held.get(k,held["bus"]),rows,strict=True):
                assert r["id"]==c["id"] and r["page"]==c["page"] and sha(TABLE/"pages"/(r["page"]+".png"))==r["page"]
                ids=r["ids"]
                text=tok.decode(ids,skip_special_tokens=True).strip()
                assert text==r["reply"] and not stops.intersection(ids[:-1])
                end=ids[-1] in stops
                assert (end and r["stop"]=="eos") or (not end and r["stop"]=="cap" and len(ids)==(64 if k=="reading" else 512))
                if k=="math":
                    ns=re.findall(r"-?[0-9]+(?:\.[0-9]+)?",text.replace(",",""))
                    flag=bool(ns and Decimal(ns[-1])==Decimal(original[c["id"]]["answer"].replace(",","")))
                elif k=="reading":
                    flag=any(normalize(text)==normalize(a) for a in spans[c["id"].split("/")[1]])
                else:
                    times=list(dict.fromkeys(re.findall(r"(?<!\d)\d{1,2}:\d\d(?!\d)",text.replace("：",":"))))
                    flag=times==keys[c["id"],int(k=="second")]
                flags[k].append(end and flag)
                outputs+=1
        flags["bus"]=list(map(all,zip(flags["first"],flags["second"],strict=True)))
        assert flags==score["per_case"][arm]
        hits[arm]=flags
        sample[arm]=arr
    intervals=0
    for name,g in score["comparisons"].items():
        for arm,d in g.items():
            delta=np.array(hits["midpoint"][name],int)-np.array(hits[arm][name],int)
            draws=np.random.default_rng(20261211).integers(len(delta),size=(10000,len(delta)))
            bounds=np.quantile(delta[draws].mean(axis=1),[.025,.975])
            assert np.allclose(bounds,d["ci95"],rtol=0,atol=1e-15)
            assert d["gains"]==int((delta>0).sum()) and d["losses"]==int((delta<0).sum())
            intervals+=1
    examples={}
    for name in held:
        for relation,pair in (("gain",(True,False)),("loss",(False,True))):
            idx=next((i for i,v in enumerate(zip(hits["midpoint"][name],hits["stock"][name],strict=True)) if v==pair),None)
            if idx is None:
                examples[name+"_"+relation]=None
                continue
            c=held[name][idx]
            dest=OUT/"examples";dest.mkdir(exist_ok=True)
            (dest/(c["page"]+".png")).write_bytes((TABLE/"pages"/(c["page"]+".png")).read_bytes())
            examples[name+"_"+relation]=dict(id=c["id"],page=c["page"],questions=c.get("questions",c.get("question")),
                answers=c.get("answers",c.get("answer")),replies={arm:[sample[arm][s][idx]["reply"] for s in
                (("first","second") if name=="bus" else (name,))] for arm in ARMS})
    write(OUT/"examples.json",examples)
    write(OUT/"audit.json",dict(result=sha(OUT/"result.json"),decoded_scored_outputs=outputs,intervals=intervals,
                               trips=len(keys)*5//2,examples=sha(OUT/"examples.json")))

if __name__=="__main__":
    main()
