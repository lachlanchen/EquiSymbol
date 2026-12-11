"""Fit terminal character weights on one GPU and compare paired free generations."""
import argparse
import fcntl
import gc
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from radial.character_chat import CharacterDocumentChat
from radial.vision_batch import backward_batch
from radial.vision_chat import VisionChat
from radial.visual_strength import GATE
from research import character_chat_refit as previous
from research.character_chat_trial import BRIDGE,SPECIALIST,ask,control_replies,effective
from research.character_practice_data import LOCAL, OUT, WEIGHT
from research.formation_views import FAMILY
from research.public_qa_data import sha,write
from research.score_formation_views import grade
from research.table_reasoning import turns
from research.vision_bridge_data import read
from research.vision_paths import gpu_lock


def fit():
    archive=read(OUT/"reservation.json")
    assert sha(LOCAL/"train.json")==archive["train"]
    if WEIGHT.exists() or (OUT/"fit.json").exists():
        raise FileExistsError("Terminal weights already exist")
    assets=read(previous.OUT/"result.json")["assets"]
    assert sha(SPECIALIST)==assets["specialist"]
    rows=read(LOCAL/"train.json")
    for row,source in zip(rows,archive["fit_rows"],strict=True):
        assert (row["head"],row["view"],sha(row["path"]))==(source["head"],source["view"],source["image"])
    start=time.monotonic()
    torch.manual_seed(612121)
    chat=VisionChat("cuda",SPECIALIST)
    params=list(chat.trainable().values())
    optimizer=torch.optim.AdamW(params,lr=3e-5,weight_decay=.01)
    def picture(row):
        with Image.open(row["path"]) as im:
            return im.convert("RGB")
    ledger=[]
    for i in range(0,len(rows),4):
        optimizer.zero_grad(set_to_none=True)
        loss,n,tokens=backward_batch(chat,rows[i:i+4],picture)
        if n!=4 or not np.isfinite(loss):
            raise ValueError("Incomplete supervised batch")
        for p in params:
            if p.grad is not None:
                p.grad.div_(n)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        ledger.append(dict(step=i//4+1,loss=loss/n,tokens=tokens,gradient_norm=float(norm)))
        if len(ledger)%64==0:
            print("Practice updates",len(ledger),"of",len(rows)//4,flush=True)
    chat.save(WEIGHT)
    write(OUT/"updates.json",ledger)
    write(OUT/"fit.json",dict(weights=sha(WEIGHT),parent=sha(SPECIALIST),updates=len(ledger),
        trainable=sum(p.numel() for p in params),supervised_tokens=sum(r["tokens"] for r in ledger),
        examples=len(rows),reservation=sha(OUT/"reservation.json"),ledger=sha(OUT/"updates.json"),
        seconds=time.monotonic()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),
        implementation=sha(__file__)))
    print("Terminal model",sha(WEIGHT),flush=True)


def generate():
    roster=read(LOCAL/"roster.json")
    reservation=read(OUT/"reservation.json")
    assert sha(LOCAL/"roster.json")==reservation["roster"]
    previous_result=read(previous.OUT/"result.json")
    assert previous_result["qualified"] and sha(previous.OUT/"result.json")==reservation["original_result"]
    assert sha(WEIGHT)==read(OUT/"fit.json")["weights"]
    for arm,weights in (("updated",WEIGHT),("released",SPECIALIST)):
        if (OUT/(arm+".json")).exists():
            raise FileExistsError("Free responses already exist")
        start=time.monotonic()
        chat=CharacterDocumentChat("cuda",BRIDGE,GATE,weights,previous.CHOICE)
        answers=[]
        for group,rows in roster.items():
            for i,row in enumerate(rows):
                for view in ("full","missing"):
                    page=sha(row[view])
                    if group=="fresh":
                        assert reservation["held"][i][view]==page
                    with Image.open(row[view]) as im:
                        record=ask(chat,turns(row["prompt"]),[im.convert("RGB")],96,
                            OUT/"examples"/(arm+"-"+view+".png") if group=="original" else None)
                    answers.append(dict(head=row["head"],group=group,view=view,page=page,**record))
                if (i+1)%16==0:
                    print(arm,group,i+1,flush=True)
        controls=control_replies(chat,roster["original"][0])
        write(OUT/(arm+".json"),dict(answers=answers,controls=controls,
            seconds=time.monotonic()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        del chat
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    write(OUT/"freeze.json",dict(files={n:sha(OUT/n) for n in ("updated.json","released.json","fit.json","reservation.json")},
        parent_result=sha(previous.OUT/"result.json"),implementation=sha(__file__)))


def score():
    assert all(sha(OUT/f)==v for f,v in read(OUT/"freeze.json")["files"].items())
    roster=read(LOCAL/"roster.json")
    outputs={arm:read(OUT/(arm+".json")) for arm in ("updated","released")}
    totals={}
    grades=[]
    for arm,replies in outputs.items():
        lookup={(r["group"],r["head"],r["view"]):r for r in replies["answers"]}
        for group,rows in roster.items():
            counts=np.zeros(4,dtype=int)
            for row in rows:
                full,missing=[lookup[group,row["head"],v] for v in ("full","missing")]
                fg,mg=grade(row,full),grade(row,missing)
                text=FAMILY(missing["text"])
                asserted=re.search(r"从[^，。；\s]{1,10}从|是(?:一个)?形声字|(?:形旁|声旁)(?:为|是)[\u3400-\u9fff]",text)
                complete=bool(fg["joint"] and fg["eos"])
                abstained=bool(mg["abstains"] and mg["eos"] and not asserted)
                clear=abstained and any(s in text for s in ("释文","说文","依据","构形","字源","文字说明","资料不足"))
                grades.append(dict(head=row["head"],group=group,arm=arm,semantic=row["semantic"],phonetic=row["phonetic"],
                    scripts=row["labels"],full=complete,missing=abstained,both=complete and abstained,explicit=clear))
                counts+=[complete,abstained,complete and abstained,clear]
            totals.setdefault(group,{})[arm]=dict(zip(("full","missing","both","explicit"),map(int,counts)))
    def hits(arm):
        return np.array([r["both"] for r in grades if r["arm"]==arm and r["group"]=="fresh"],dtype=int)
    diff=hits("updated")-hits("released")
    ci=np.quantile(np.random.default_rng(612121).choice(diff,(10000,len(diff))).mean(axis=1),[.025,.975])
    controls={k:effective(r)==effective(outputs["released"]["controls"][k]) for k,r in outputs["updated"]["controls"].items()}
    u,r=totals["fresh"]["updated"],totals["fresh"]["released"]
    qualified=bool(ci[0]>0 and u["full"]>=r["full"] and u["missing"]>=r["missing"] and
                   totals["original"]["updated"]["both"]==1 and all(controls.values()))
    write(OUT/"grades.json",grades)
    assets=dict(read(previous.OUT/"result.json")["assets"],specialist=sha(WEIGHT))
    result=dict(qualified=qualified,totals=totals,paired=dict(n=len(diff),gains=int(sum(diff>0)),losses=int(sum(diff<0)),
                       difference=float(diff.mean()),interval=ci.tolist()),controls=controls,assets=assets,
                grades=sha(OUT/"grades.json"),freeze=sha(OUT/"freeze.json"))
    write(OUT/"result.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","generate","score"))
    stage=parser.parse_args().stage
    if stage=="score":
        score()
    else:
        with gpu_lock().open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stage=="fit":
                fit()
            else:
                with torch.inference_mode():
                    generate()
