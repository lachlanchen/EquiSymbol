"""Single-device, resumable adaptation. A file hash identifies one immutable training round."""

import argparse
import fcntl
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
import torch

from radial.vision_chat import VisionChat, PROMOTED
from research.chat_assets import checksum
from research.vision_data import WORK, atom, digest, rank
from research.vision_printed_language import evaluate_pictures
from research import vision_energy

PUBLIC = Path("evidence/multimodal")
ROOT = WORK / "rounds"


def records(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def load_image(row):
    if not row.get("image"):
        return None
    p = WORK / "images" / row["image"]
    with Image.open(p) as im:
        return im.convert("RGB")


def correctness(task, actual, expected):
    def clean(s):
        return s.strip().rstrip(".。").strip().casefold()
    if task == "science":
        return clean(actual) == clean(expected)
    if task == "chart":
        a,b = clean(actual).replace(",", ""), clean(expected).replace(",", "")
        try:
            return abs(float(a)-float(b)) <= .05 * abs(float(b))
        except ValueError:
            return a == b
    if task == "translation":
        # Character n-gram F2 with effective order 1..6 on whitespace-stripped strings.
        from collections import Counter
        a, b = ("".join(clean(s).split()) for s in (actual,expected))
        ps, rs = [], []
        for n in range(1, min(6,len(a),len(b))+1):
            x,y = (Counter(t[i:i+n] for i in range(len(t)-n+1)) for t in (a,b))
            hit = sum((x & y).values())
            ps.append(hit / x.total()); rs.append(hit / y.total())
        if not ps or not sum(ps) or not sum(rs):
            return 0.
        p,r = sum(ps)/len(ps), sum(rs)/len(rs)
        return 5*p*r/(4*p+r)
    return None


@torch.inference_mode()
def evaluate(chat, rows, controls):
    chat.model.eval()
    out = []
    families = defaultdict(list)
    for row in rows:
        families[row["task"]].append(row)
    for domain, cohort in families.items():
        for i, r in enumerate(cohort):
            image = load_image(r)
            loss = chat.loss(r["prompt"],image,r["answer"])
            if loss is None:
                raise ValueError("Held prompt exceeds budget")
            bits = float(loss[0])/math.log(2)
            record = dict(group=r["group"],task=domain,bits_per_token=bits,tokens=loss[1],
                          raster_counts=list(chat.last_raster_counts),pixel_bce=float(chat.last_pixel_loss))
            if image is not None or domain=="translation" or (controls and i<3):
                limit = 40 if image is not None else 100
                result = chat.answer(r["prompt"], image, limit)
                record["free"] = result
                record["score"] = correctness(domain,result["text"],r["answer"])
                if controls and image is not None:
                    other=cohort[(i+1)%len(cohort)]
                    swapped=chat.answer(r["prompt"], load_image(other), limit)
                    record.update(swapped=swapped,swapped_group=other["group"],
                                  swapped_score=correctness(domain,swapped["text"],r["answer"]))
            out.append(record)
    by = {}
    for task, cohort in families.items():
        sub = [v for v in out if v["task"]==task]
        scores = [v["score"] for v in sub if v.get("score") is not None]
        intersection,union,count = (sum(v["raster_counts"][i] for v in sub) for i in range(3))
        by[task] = {"next_shape_iou":intersection/union if union else None,"visible_tokens":count,"n":len(cohort),"bits":sum(v["bits_per_token"] for v in sub)/len(sub),
                    "free_score_sum":float(sum(scores)),"scored":len(scores)}
    return {"domains":by,"rows":out}


def accepted(before, after):
    deltas = {k: v["bits"] - before[k]["bits"] for k,v in after.items()}
    hits = sum(after[k]["free_score_sum"] - before[k]["free_score_sum"] for k in ("chart","science"))
    return {"accepted": sum(deltas.values())<0 and max(deltas.values())<=.2 and hits>=-1,
            "bits_delta":deltas,"visual_hit_change":hits}


def main(manifest, weight_storage=None):
    from research.vision_training_storage import configure, restore, logical_parameters
    delivery = WORK / "intake" / (manifest.stem + ".json")
    if weight_storage is None and manifest.parent.name == "queue" and delivery.is_file():
        weight_storage = json.loads(delivery.read_text()).get("weight_storage")
    weight_storage = weight_storage or "bf16"
    storage = configure(weight_storage, PUBLIC / "deterministic-storage/result.json")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one CUDA device")
    torch.manual_seed(20261211)
    torch.set_num_threads(2)
    training = records(manifest)
    if not training:
        raise ValueError("Empty training manifest")
    key = checksum(manifest)
    work = ROOT / key
    work.mkdir(parents=True,exist_ok=True)
    event = PUBLIC / "rounds" / key
    event.mkdir(parents=True, exist_ok=True)
    if (event/"result.json").exists():
        print("Completed round",key,flush=True)
        return
    initial = checksum(PROMOTED) if PROMOTED.exists() else None
    startfile = work/"lineage.json"
    code = {path:checksum(Path(path)) for path in ("radial/vision_chat.py","research/train_vision_chat.py")}
    bindings = dict(train=key,parent=initial,base=checksum(PUBLIC/"assets.json"),alphabet=checksum(Path("models/vision-chat/alphabet.json")),code=code,
                    intake_validation=(checksum(WORK/"intake"/(manifest.stem+".held.jsonl")) if manifest.parent.name=="queue" else None),
                    validation=checksum(WORK/"validation.jsonl"),test=checksum(WORK/"test.jsonl"))
    bindings.update(storage)
    if startfile.exists() and json.loads(startfile.read_text()) != bindings:
        # A crash after promotion may leave an already committed terminal result.
        raise ValueError("Round inputs or previous serving checkpoint changed")
    atom(startfile,bindings)
    chat = restore(weight_storage, PROMOTED if initial else None)
    parameter_count = logical_parameters(chat)
    trainable=chat.trainable()
    optimizer=torch.optim.AdamW(trainable.values(),lr=4e-5,weight_decay=.01)
    validation=records(WORK/"validation.jsonl")
    held=records(WORK/"test.jsonl")
    first_round=manifest.resolve()==(WORK/"train.jsonl").resolve()
    if not first_round:
        held_path=WORK/"intake"/(manifest.stem+".held.jsonl")
        validation+=records(held_path)
    score_dir=event if first_round else work
    prior=score_dir/"development-before.json"
    if not prior.exists():
        atom(prior,evaluate(chat,validation,False))
    printed_dev=score_dir/"printed-development-before.json"
    if not printed_dev.exists():
        evaluate_pictures(chat,validation,printed_dev,correctness)
    if first_round and not (event/"test-before.json").exists():
        atom(event/"test-before.json",evaluate(chat,held,True))
    if first_round and not (event/"printed-before.json").exists():
        evaluate_pictures(chat,held,event/"printed-before.json",correctness)
    order=list(range(len(training)))
    if not first_round:
        replay=sorted(records(WORK/"train.jsonl"),key=lambda r:rank(key+r["group"]))
        training.extend(replay[:max(1,len(order)//2)])
        order=sorted(range(len(training)),key=lambda i:rank(key+str(i)))
    checkpoint=work/"state.pt"
    pos,steps,targets,elapsed,skipped=0,0,0,0.,0
    previous_mj=0
    if checkpoint.exists():
        state=torch.load(checkpoint,weights_only=True,map_location="cpu")
        with torch.no_grad():
            for k,v in state["weights"].items():
                trainable[k].copy_(v)
        previous_mj=state["board_mj"]
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        pos,steps,targets,elapsed,skipped=(state[k] for k in ("pos","steps","targets","elapsed","skipped"))
    power_start=vision_energy.snapshot()
    tic=time.monotonic()
    def save():
        tmp=checkpoint.with_suffix(".tmp")
        torch.save(dict(pos=pos,steps=steps,targets=targets,skipped=skipped,elapsed=elapsed+time.monotonic()-tic,
                        weights={k:v.detach().cpu() for k,v in trainable.items()},optimizer=optimizer.state_dict(),
                        board_mj=vision_energy.cumulative(previous_mj,power_start),
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
        tmp.replace(checkpoint)
    print(json.dumps(dict(start=pos,examples=len(order),total_parameters=parameter_count,
                          trainable_parameters=sum(p.numel() for p in trainable.values()),device=torch.cuda.get_device_name())),flush=True)
    # Frozen backbone has no active dropout. Eval mode preserves identical teacher and serving semantics.
    while pos < len(order):
        batch=order[pos:pos+4]
        optimizer.zero_grad(set_to_none=True)
        contributing=0
        logged=[]
        for i in batch:
            r=training[i]
            value=chat.loss(r["prompt"],load_image(r),r["answer"])
            if value is None:
                skipped+=1
                continue
            loss,n=value
            (loss + .15 * chat.last_pixel_loss).backward()
            contributing+=1
            targets+=n
            logged.append(float(loss.detach()))
        if contributing:
            for p in trainable.values():
                if p.grad is not None:
                    p.grad.div_(contributing)
            torch.nn.utils.clip_grad_norm_(trainable.values(),1.,error_if_nonfinite=True)
            optimizer.param_groups[0]["lr"]=4e-5*min((steps+1)/32,1.)
            optimizer.step()
            steps+=1
        pos+=len(batch)
        if steps%25==0 or pos==len(order):
            info=dict(rows=pos,total=len(order),steps=steps,targets=targets,skipped=skipped,
                      loss=sum(logged)/len(logged) if logged else None,seconds=elapsed+time.monotonic()-tic)
            print(json.dumps(info),flush=True)
            atom(work/"progress.json",info)
        if steps%100==0 or pos==len(order):
            save()
    duration=elapsed+time.monotonic()-tic
    energy_mj=vision_energy.cumulative(previous_mj,power_start)
    candidate=work/"candidate.safetensors"
    chat.save(candidate)
    after=evaluate(chat,validation,False)
    atom(score_dir/"development-after.json",after)
    decision=accepted(json.loads(prior.read_text())["domains"],after["domains"])
    printed_after=score_dir/"printed-development-after.json"
    evaluate_pictures(chat,validation,printed_after,correctness)
    previous_dev=json.loads(prior.read_text())["domains"]
    typed_delta=(after["domains"]["translation"]["free_score_sum"]-previous_dev["translation"]["free_score_sum"])/previous_dev["translation"]["scored"]
    printed_delta=json.loads(printed_after.read_text())["mean_chrf"]-json.loads(printed_dev.read_text())["mean_chrf"]
    pixel_gain=sum(after["domains"][k]["next_shape_iou"]-previous_dev[k]["next_shape_iou"] for k in previous_dev)/len(previous_dev)
    decision.update(typed_chrf_change=typed_delta,printed_chrf_change=printed_delta,next_shape_iou_change=pixel_gain)
    decision["accepted"] = decision["accepted"] and min(typed_delta,printed_delta)>=-.03 and (not first_round or pixel_gain>0)
    if not first_round:
        decision["accepted"] = decision["accepted"] and decision["bits_delta"]["new_material"] < 0
    if first_round:
        atom(event/"test-after.json",evaluate(chat,held,True))
        evaluate_pictures(chat,held,event/"printed-after.json",correctness)
        chat.use_shapes(False)
        atom(event/"test-without-shape-conditioning.json",evaluate(chat,held,False))
        chat.use_shapes(True)
    result=dict(bindings=bindings,decision=decision,rows=len(order),skipped=skipped,steps=steps,targets=targets,
                total_parameters=parameter_count,
                trainable_parameters=sum(p.numel() for p in trainable.values()),training_seconds=duration,
                training_board_kwh=energy_mj/3.6e9 if energy_mj is not None else None,
                peak_allocated=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),candidate=checksum(candidate))
    # A stable decision record permits idempotent recovery if interrupted during promotion.
    atom(work/"completed.json",result)
    finish(event,work,result)


def finish(event,work,result):
    if result["decision"]["accepted"]:
        current=checksum(PROMOTED) if PROMOTED.exists() else None
        if current not in (result["candidate"],result["bindings"]["parent"]):
            raise ValueError("Another serving checkpoint superseded this round")
        candidate=work/"candidate.safetensors"
        if checksum(candidate)!=result["candidate"]:
            raise ValueError("Candidate changed")
        PROMOTED.parent.mkdir(parents=True,exist_ok=True)
        tmp=PROMOTED.with_suffix(".tmp")
        tmp.write_bytes(candidate.read_bytes())
        tmp.replace(PROMOTED)
    atom(event/"result.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,default=WORK/"train.jsonl")
    from research.vision_training_storage import MODES
    p.add_argument("--weight-storage", choices=MODES, help="Override the incoming round's storage method")
    args=p.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        key=checksum(args.manifest)
        work=ROOT/key
        result=work/"completed.json"
        event=PUBLIC/"rounds"/key
        if result.exists() and not (event/"result.json").exists():
            finish(event,work,json.loads(result.read_text()))
        else:
            main(args.manifest, args.weight_storage)
