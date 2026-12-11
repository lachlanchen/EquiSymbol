"""Evaluate one fixed visual interpolation on new archived tables and pictured passages."""
import argparse
import fcntl
import gc
import gzip
import json
import os
import re
import time
from decimal import Decimal
from pathlib import Path

import torch

from radial.long_vision import LongVisionChat
from radial.vision_bridge import VisionBridgeChat
from radial.vision_bridge_midpoint import MidpointBridgeChat
from research.public_qa_data import OUT as QA, WORK, data, norm, page, rank, sha, write
from research.public_qa_run import CONTROLS, load
from research.public_qa_score import grade, paired
from research.table_reasoning import turns
from research.table_reasoning_data import ROOT as TABLE, PINS, put, raster, tab_fields
from research.vision_bridge_data import OUT as FIRST, cohort, new_buses, read
from research.vision_bridge_trial import emit, text_probe, PREVIOUS_WEIGHT
from research.vision_paths import gpu_lock

OUT=Path("evidence/vision-bridge-midpoint-v1")
LOCAL=WORK/"vision-midpoint"
WEIGHT=CONTROLS/"vision-bridge.safetensors"
ARMS=("previous","bridge","midpoint","stock")


def prepare():
    assert all(sha(TABLE/k)==v for k,v in PINS.items())
    old=read(TABLE/"test-math.json")+cohort("math")
    official=read(TABLE/"test1k.json")
    occupied={norm(official[r["id"]]["table"]) for r in old}
    maths=[]
    for key in sorted(official,key=lambda k:rank("tabmwp/"+k)):
        row=official[key]
        layout=tab_fields(row)
        signature=norm(row["table"])
        if layout is None or signature in occupied:
            continue
        occupied.add(signature)
        maths.append(dict(id=key,question=row["question"]+"\nGive the final numeric answer.",
                          page=put(raster(row["table_title"] or "Table",layout)),answer=row["answer"]))
        if len(maths)==160:
            break
    old_bus=read(TABLE/"test-bus.json")+cohort("bus")
    buses,excluded=new_buses(old_bus)
    blocked=set(read(QA/"reservation.json")["ids"]) | set(read(QA/"overlap.json")["matches"])
    blocked.update(read(Path("evidence/visual-residual-v1/registration.json"))["ids"])
    blocked.update(r["id"] for r in cohort("reading"))
    taken={r["page"] for name in ("math-fit","reading-fit","bus-fit") for r in cohort(name)}
    passages=[]
    for r in sorted((r for r in data() if r["task"]=="xquad" and r["id"] not in blocked),key=lambda x:rank(x["id"])):
        image=put(page(r["passage"]))
        if image in taken:
            continue
        passages.append(dict(id=r["id"],question="问题："+r["question"]+"\n请仅用原文中最短的连续片段回答。",page=image,answer=r["gold"]))
        if len(passages)==32:
            break
    held={"math":maths,"reading":passages,"bus":buses}
    old_pages={r["page"] for r in old+old_bus+cohort("reading")}
    old_trips={f[2] for r in old_bus for f in r["times"]}
    assert not {r["page"] for v in held.values() for r in v} & (taken | old_pages)
    assert not {f[2] for r in buses for f in r["times"]} & old_trips
    for name,records in held.items():
        write(LOCAL/(name+".json"),records)
    write(OUT/"data.json",dict(counts={k:len(v) for k,v in held.items()},excluded_routes=excluded,
        ids={k:[r["id"] for r in v] for k,v in held.items()},manifests={k:sha(LOCAL/(k+".json")) for k in held},
        checkpoint=sha(WEIGHT),prior=sha(PREVIOUS_WEIGHT),original_result=sha(FIRST/"result.json"),
        runner=sha(__file__),midpoint=sha("radial/vision_bridge_midpoint.py"),protocol=sha(OUT/"protocol.md")))


def sources():
    reg=read(OUT/"data.json")
    assert sha(__file__)==reg["runner"] and sha("radial/vision_bridge_midpoint.py")==reg["midpoint"]
    assert sha(WEIGHT)==reg["checkpoint"]==read(FIRST/"fit.json")["checkpoint"] and sha(PREVIOUS_WEIGHT)==reg["prior"]
    for k,h in reg["manifests"].items():
        assert sha(LOCAL/(k+".json"))==h
    return {k:read(LOCAL/(k+".json")) for k in reg["manifests"]}


def run():
    held=sources()
    arms,probes={},{}
    for arm in ARMS:
        if arm=="stock":
            model,proc=load("stock")
        else:
            if arm=="previous":
                chat=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",PREVIOUS_WEIGHT)
            else:
                cls=MidpointBridgeChat if arm=="midpoint" else VisionBridgeChat
                chat=cls("cuda",checkpoint=WEIGHT)
            model,proc=chat.model.eval(),chat.processor
        proc.tokenizer.padding_side="left"
        probes[arm]=text_probe(model,proc)
        start=time.monotonic()
        out={}
        for key in ("math","reading"):
            out[key]=emit(model,proc,[(r["id"],turns(r["question"]),r["page"]) for r in held[key]],512 if key=="math" else 64)
        follow=held["bus"]
        out["first"]=emit(model,proc,[(r["id"],turns(r["questions"][0]),r["page"]) for r in follow],512)
        out["second"]=emit(model,proc,[(r["id"],turns(r["questions"][1],r["questions"][0],a["reply"]),r["page"])
                                      for r,a in zip(follow,out["first"],strict=True)],512)
        p=OUT/(arm+".json.gz")
        p.write_bytes(gzip.compress(json.dumps(out,ensure_ascii=False).encode(),mtime=0))
        arms[arm]=dict(sha256=sha(p),seconds=time.monotonic()-start)
        print("finished",arm,arms[arm],flush=True)
        if arm!="stock":
            del chat
        del model,proc
        gc.collect()
        torch.cuda.empty_cache()
    assert probes["midpoint"]==probes["bridge"]==probes["stock"]
    write(OUT/"freeze.json",dict(arms=arms,probes=probes,data=sha(OUT/"data.json")))


def score():
    held=sources()
    frozen=read(OUT/"freeze.json")
    assert sha(OUT/"data.json")==frozen["data"]
    hits,summary={},{}
    for arm in ARMS:
        p=OUT/(arm+".json.gz")
        assert sha(p)==frozen["arms"][arm]["sha256"]
        outs=json.loads(gzip.decompress(p.read_bytes()))
        flags={}
        for key,stream in outs.items():
            cases=held["bus" if key in ("first","second") else key]
            flags[key]=[]
            for pred,c in zip(stream,cases,strict=True):
                assert pred["id"]==c["id"] and pred["page"]==c["page"]
                if key=="math":
                    nums=re.findall(r"-?\d+(?:\.\d+)?",pred["reply"].replace(",",""))
                    ok=bool(nums and Decimal(nums[-1])==Decimal(c["answer"].replace(",","")))
                elif key=="reading":
                    ok=grade(dict(**pred,task="xquad_image"),c["answer"])["hit"]
                else:
                    times=list(dict.fromkeys(re.findall(r"(?<!\d)\d{1,2}:\d\d(?!\d)",pred["reply"].replace("：",":"))))
                    ok=times==c["answers"][int(key=="second")].split(" → ")
                flags[key].append(ok and pred["stop"]=="eos")
        flags["bus"]=[all(pair) for pair in zip(flags["first"],flags["second"],strict=True)]
        hits[arm]=flags
        summary[arm]=dict(correct={k:sum(v) for k,v in flags.items()},caps={k:sum(r["stop"]=="cap" for r in v) for k,v in outs.items()},
                          tokens={k:sum(len(r["ids"]) for r in v) for k,v in outs.items()})
    differences={k:{arm:paired(hits["midpoint"][k],hits[arm][k]) for arm in ("previous","stock","bridge")} for k in held}
    low=lambda k,a:differences[k][a]["ci95"][0]
    qualified=(low("math","previous")>0 and low("math","stock")>-.10 and low("reading","previous")>-.10 and
               low("bus","previous")>-.10 and differences["bus"]["stock"]["mean"]>0)
    write(OUT/"result.json",dict(freeze=sha(OUT/"freeze.json"),counts={k:len(v) for k,v in held.items()},
        arms=summary,comparisons=differences,qualified=qualified,per_case=hits))
    print(summary,"qualified",qualified,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","run","score"))
    action=parser.parse_args().action
    if action=="run":
        with gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    elif action=="prepare":
        prepare()
    else:
        score()
