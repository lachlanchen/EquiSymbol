"""Check the fixed tail average and independently reserved transfer panel."""
import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from research.chat_assets import checksum
from research.vision_data import WORK, atom, collect_images, dialogue, translations, write_manifest
from research.vision_intake import raster_id
from research.vision_average import ROOT,PUBLIC
from research.train_vision_chat import accepted,evaluate,correctness,records
from research.vision_printed_language import evaluate_pictures
from radial.vision_chat import VisionChat,PROMOTED


def reserve():
    root=PUBLIC/"average"
    previous=[]
    for p in [WORK/"train.jsonl",WORK/"validation.jsonl",WORK/"test.jsonl",
              *(WORK/"queue").glob("*.jsonl"),*(WORK/"intake").glob("*.held.jsonl")]:
        previous.extend(records(p))
    def normalized(row):
        return " ".join(row["prompt"].casefold().split())
    banned={r["group"] for r in previous}
    texts={normalized(r) for r in previous}
    digests={raster_id((WORK/"images"/v).read_bytes()) for v in {r["image"] for r in previous if r.get("image")}}
    fresh=[]
    for task in ("chart","science","translation","dialogue_en","dialogue_zh"):
        if task in ("chart","science"):
            rows=collect_images(task,"test",240,banned)
        elif task=="translation":
            rows=translations("test",240,banned)
        else:
            rows=dialogue(task[-2:],banned)
        subset=[]
        for row in rows:
            text=normalized(row)
            if text in texts or row["group"] in banned:
                continue
            if row.get("image"):
                key=raster_id((WORK/"images"/row["image"]).read_bytes())
                if key in digests:
                    continue
                digests.add(key)
            texts.add(text)
            banned.add(row["group"])
            subset.append(row)
            if len(subset)==24:
                break
        if len(subset)!=24:
            raise ValueError(f"Insufficient new {task} sources")
        fresh.extend(subset)
    target=ROOT/"fresh.jsonl"
    manifest=write_manifest(target,fresh)
    selection=[{k:r.get(k) for k in ("task","group","image")} for r in fresh]
    atom(root/"fresh-roster.json",dict(protocol=checksum(Path("research/vision-average.md")),manifest=manifest,sources=selection))


def check(original,current,original_print,current_print):
    prior=original["domains"]
    after=current["domains"]
    decision=accepted(prior,after)
    typed=(after["translation"]["free_score_sum"]-prior["translation"]["free_score_sum"])/prior["translation"]["scored"]
    printed=current_print["mean_chrf"]-original_print["mean_chrf"]
    iou=sum(after[k]["next_shape_iou"]-prior[k]["next_shape_iou"] for k in prior)/len(prior)
    decision.update(typed_chrf_change=typed,printed_chrf_change=printed,next_shape_iou_change=iou)
    decision["accepted"]=decision["accepted"] and min(typed,printed)>=-.03 and iou>0
    return decision


def score():
    torch.set_num_threads(2)
    root=PUBLIC/"average"
    if (root/"result.json").exists():
        return
    roster=json.loads((root/"fresh-roster.json").read_text())
    snap=json.loads((root/"snapshots.json").read_text())
    if snap["protocol"]!=roster["protocol"] or checksum(ROOT/"fresh.jsonl")!=roster["manifest"]["sha256"]:
        raise ValueError("Source reservation mismatch")
    key=snap["train"]
    primary=PUBLIC/"rounds"/key
    fit=json.loads((primary/"result.json").read_text())
    last=WORK/"rounds"/key/"candidate.safetensors"
    avg=ROOT/"average.safetensors"
    if checksum(last)!=fit["candidate"] or checksum(avg)!=snap["average"]:
        raise ValueError("Candidate weights differ")
    actual=load_file(str(last))
    saved=load_file(str(ROOT/f"step-{snap['steps'][-1]}.safetensors"))
    if set(actual)!=set(saved) or any(not torch.equal(actual[k],saved[k]) for k in actual):
        raise ValueError("Tail snapshot differs from the trained model")
    fresh=records(ROOT/"fresh.jsonl")
    dev=records(WORK/"validation.jsonl")
    for name,weights in (("original",None),("last",last),("average",avg)):
        torch.manual_seed(20261211)
        chat=VisionChat("cuda",weights)
        data=evaluate(chat,fresh,True)
        atom(root/(name+"-fresh.json"),data)
        evaluate_pictures(chat,fresh,root/(name+"-printed.json"),correctness)
        if name=="average":
            atom(root/"average-dev.json",evaluate(chat,dev,False))
            evaluate_pictures(chat,dev,root/"average-dev-printed.json",correctness)
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    def read(p):
        return json.loads(p.read_text())
    d=check(read(primary/"development-before.json"),read(root/"average-dev.json"),
            read(primary/"printed-development-before.json"),read(root/"average-dev-printed.json"))
    f=check(read(root/"original-fresh.json"),read(root/"average-fresh.json"),
            read(root/"original-printed.json"),read(root/"average-printed.json"))
    other=[]
    for p in (WORK/"queue").glob("*.jsonl"):
        path=PUBLIC/"rounds"/checksum(p)/"result.json"
        other.append(read(path)["decision"]["accepted"])
    earlier_accepted=fit["decision"]["accepted"] or any(other)
    qualified=d["accepted"] and f["accepted"]
    promoted=False
    if qualified and not earlier_accepted:
        if PROMOTED.exists() and checksum(PROMOTED)!=snap["average"]:
            raise ValueError("Another serving checkpoint exists")
        PROMOTED.parent.mkdir(parents=True,exist_ok=True)
        temp=PROMOTED.with_suffix(".tmp")
        temp.write_bytes(avg.read_bytes())
        temp.replace(PROMOTED)
        promoted=True
    atom(root/"result.json",dict(snapshots=checksum(root/"snapshots.json"),fresh_roster=checksum(root/"fresh-roster.json"),
        development=d,fresh=f,qualified=qualified,promoted=promoted,earlier_accepted=earlier_accepted,
        average=snap["average"],test_files={p.name:checksum(p) for p in root.glob("*.json") if p.name!="result.json"}))


if __name__=="__main__":
    import fcntl
    from research.vision_owner import PROJECT_LOCK
    parser=argparse.ArgumentParser()
    parser.add_argument("--reserve",action="store_true")
    args=parser.parse_args()
    if args.reserve:
        reserve()
    else:
        with PROJECT_LOCK.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            score()
