"""Fit the picture-only decision on measured training outcomes and evaluate all controls."""
import argparse
from contextlib import nullcontext
from decimal import Decimal
import fcntl
import gc
import gzip
import json
import os
import re
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from radial.long_vision import LongVisionChat
from radial.vision_bridge import VisionBridgeChat
from radial.vision_bridge_midpoint import MidpointBridgeChat
from radial.visual_strength import AdaptiveBridgeChat, PictureGate, GATE, layout, perturbed
from research.public_qa_data import sha, write
from research.public_qa_run import CONTROLS, load
from research.public_qa_score import grade, paired
from research.table_reasoning import pictured, turns
from research.vision_bridge_data import read
from research.vision_bridge_midpoint import WEIGHT
from research.vision_bridge_trial import emit, text_probe, PREVIOUS_WEIGHT
from research.vision_paths import gpu_lock
from research.visual_strength_data import OUT, sources

CONTENDERS = ("bridge","midpoint","previous","stock","adaptive")


def model_for(arm):
    if arm == "stock":
        model, processor = load("stock")
        return model, processor, None
    if arm == "previous":
        chat = LongVisionChat("cuda", CONTROLS/"natural-formation.safetensors", PREVIOUS_WEIGHT)
    else:
        cls = {"bridge":VisionBridgeChat, "midpoint":MidpointBridgeChat, "adaptive":AdaptiveBridgeChat}[arm]
        chat = cls("cuda", checkpoint=WEIGHT)
    return chat.model.eval(), chat.processor, chat


def run_groups(arm, cases, strengths):
    model, proc, chat = model_for(arm)
    proc.tokenizer.padding_side = "left"
    probe = text_probe(model, proc)
    replies = {}
    for task, records in cases.items():
        outputs = {}
        for scale in sorted({strengths[r["page"]] for r in records}):
            group = [r for r in records if strengths[r["page"]] == scale]
            if arm == "adaptive":
                assert all(chat.gate.choose([pictured(r["page"])]) == scale for r in group)
            with (chat.strength_scope(scale) if arm == "adaptive" else nullcontext()):
                if task == "bus":
                    first = emit(model, proc, [(r["id"],turns(r["questions"][0]),r["page"]) for r in group],512)
                    second = emit(model, proc, [(r["id"],turns(r["questions"][1],r["questions"][0],a["reply"]),r["page"])
                                                  for r,a in zip(group,first,strict=True)],512)
                    outputs.update({f["id"]:[f,s] for f,s in zip(first,second,strict=True)})
                else:
                    results = emit(model,proc,[(r["id"],turns(r["question"]),r["page"]) for r in group],
                                   512 if task == "math" else 64)
                    outputs.update({a["id"]:[a] for a in results})
        replies[task] = [outputs[r["id"]] for r in records]
        print(arm, task, len(outputs), flush=True)
    return replies, probe


def save_replies(split, arm, replies):
    path = OUT/(split+"-"+arm+".json.gz")
    path.write_bytes(gzip.compress(json.dumps(replies,ensure_ascii=False).encode(),mtime=0))
    return sha(path)


def answers(split, arm, freeze):
    path = OUT/(split+"-"+arm+".json.gz")
    assert sha(path) == freeze["arms"][arm]["sha256"]
    return json.loads(gzip.decompress(path.read_bytes()))


def correct(task, row, outputs):
    assert len(outputs) == (2 if task == "bus" else 1)
    assert all(a["id"] == row["id"] and a["page"] == row["page"] for a in outputs)
    if any(a["stop"] != "eos" for a in outputs):
        return False
    reply = outputs[0]["reply"]
    if task == "math":
        numbers = re.findall(r"-?\d+(?:\.\d+)?", reply.replace(",",""))
        return bool(numbers and Decimal(numbers[-1]) == Decimal(row["answer"].replace(",","")))
    if task == "bus":
        for a, gold in zip(outputs,row["answers"],strict=True):
            times = list(dict.fromkeys(re.findall(r"(?<!\d)\d{1,2}:\d\d(?!\d)",a["reply"].replace("：",":"))))
            if times != gold.split(" → "):
                return False
        return True
    return grade(dict(**outputs[0],task="xquad_image"),row["answer"])["hit"]


def freeze(split):
    cases = sources(split)
    gate = PictureGate() if split == "held" else None
    strengths = {r["page"]:gate.choose([pictured(r["page"])]) if gate else 1.
                 for v in cases.values() for r in v}
    arms = CONTENDERS if gate else ("bridge","midpoint")
    hashes, probes = {}, {}
    for arm in arms:
        start = time.monotonic()
        replies, probes[arm] = run_groups(arm,cases,strengths)
        hashes[arm] = dict(sha256=save_replies(split,arm,replies),seconds=time.monotonic()-start)
        gc.collect()
        torch.cuda.empty_cache()
    assert probes["bridge"] == probes["midpoint"]
    if gate:
        assert probes["stock"] == probes["bridge"] == probes["adaptive"]
    write(OUT/(split+"-freeze.json"),dict(arms=hashes,probes=probes,strengths=strengths,
          gate=sha(GATE) if gate else None, sources=sha(OUT/"sources.json"), bridge=sha(WEIGHT),
          previous=sha(PREVIOUS_WEIGHT), impl=sha("radial/visual_strength.py"), runner=sha(__file__)))


def fit():
    cases = sources("calibration")
    frozen = read(OUT/"calibration-freeze.json")
    predictors = [answers("calibration",a,frozen) for a in ("bridge","midpoint")]
    x, y, detail = [], [], {}
    for task, rows in cases.items():
        votes = []
        for i, r in enumerate(rows):
            full, half = [correct(task,r,arm[task][i]) for arm in predictors]
            votes.append(dict(id=r["id"],page=r["page"],full=full,half=half))
            if full != half:
                image = pictured(r["page"])
                x.extend((layout(image),layout(perturbed(image))))
                y.extend((int(full),int(full)))
        detail[task] = votes
    constant, weights, intercept = None, [], 0.
    if len(set(y)) == 2:
        estimator = LogisticRegression(C=1.,class_weight="balanced",solver="liblinear",random_state=20261214)
        estimator.fit(x,y,sample_weight=np.full(len(y),.5))
        weights, intercept = estimator.coef_[0].tolist(), estimator.intercept_[0].item()
    else:
        constant = 1. if not y or y[0] else .5
    write(GATE,dict(coefficients=weights, intercept=intercept, constant=constant,
                    calibration=sha(OUT/"calibration-freeze.json")))
    write(OUT/"fit.json",dict(gate=sha(GATE), records=detail, full_wins=sum(y)//2,half_wins=(len(y)-sum(y))//2,
                              parameters=len(weights)+1, calibration=sha(OUT/"calibration-freeze.json")))
    print("fitted gate",len(weights),sum(y)//2,(len(y)-sum(y))//2,flush=True)


def score():
    cases = sources("held")
    record = read(OUT/"held-freeze.json")
    assert record["gate"] == sha(GATE) == read(OUT/"fit.json")["gate"]
    response = {arm:answers("held",arm,record) for arm in CONTENDERS}
    hits = {arm:{task:[correct(task,r,a) for r,a in zip(rows,response[arm][task],strict=True)]
                 for task,rows in cases.items()} for arm in CONTENDERS}
    gate = PictureGate()
    decisions = {}
    examples = {}
    for task, rows in cases.items():
        decisions[task] = []
        for i,r in enumerate(rows):
            image = pictured(r["page"])
            strength = gate.choose([image])
            chosen = "bridge" if strength==1 else "midpoint"
            assert strength == record["strengths"][r["page"]]
            assert response["adaptive"][task][i] == response[chosen][task][i]
            decisions[task].append(dict(id=r["id"],strength=strength,perturbed=gate.choose([perturbed(image)])))
            category = "hit" if hits["adaptive"][task][i] else "miss"
            examples.setdefault(task,{}).setdefault(category,dict(case=r,output=response["adaptive"][task][i]))
    comparison={k:{a:paired(hits["adaptive"][k],hits[a][k]) for a in CONTENDERS if a!="adaptive"} for k in cases}
    bounds={f"{k}_{a}":comparison[k][a]["ci95"][0] for k,a in
            (("math","previous"),("math","stock"),("bus","stock"),("bus","bridge"),("reading","bridge"))}
    passed=all(v > (0 if k in ("math_previous","bus_stock") else -.10) for k,v in bounds.items())
    write(OUT/"result.json",dict(counts={k:len(v) for k,v in cases.items()},
          correct={a:{k:sum(v) for k,v in data.items()} for a,data in hits.items()},
          hits=hits,comparisons=comparison,lower_bounds=bounds,qualified=passed,decisions=decisions,
          freeze=sha(OUT/"held-freeze.json"),fit=sha(OUT/"fit.json")))
    write(OUT/"examples.json",examples)
    print("qualified",passed,bounds,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("calibration","fit","held","score"))
    stage=parser.parse_args().stage
    if stage in ("calibration","held"):
        with gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            freeze(stage)
    else:
        {"fit":fit,"score":score}[stage]()
