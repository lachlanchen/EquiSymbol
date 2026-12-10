"""Audit the batched optical objective, then train and assess one matching full pass."""
import fcntl
import gc
import json
import math
from pathlib import Path
from statistics import median
import time

from safetensors.torch import save_file
import torch

from radial.vision_batch import backward_batch
from radial.vision_chat import VisionChat
from research.chat_assets import checksum
from research.train_vision_chat import PUBLIC, correctness, evaluate, load_image, records
from research.vision_data import WORK, atom
from research.vision_energy import cumulative, snapshot
from research.vision_owner import PROJECT_LOCK
from research.vision_printed_language import evaluate_pictures

OUT = PUBLIC / "batched"
PRIVATE = WORK / "batched"


def serial(chat, group):
    sum_loss = 0.
    targets = consumed = 0
    for row in group:
        pair = chat.loss(row["prompt"], load_image(row), row["answer"])
        if pair is not None:
            loss, tokens = pair
            objective = loss + .15*chat.last_pixel_loss
            objective.backward()
            sum_loss += float(objective.detach())
            targets += tokens
            consumed += 1
    return sum_loss, consumed, targets


def check(chat, rows, bindings):
    result = []
    for i in range(8):
        group = rows[4*i:4*i+4]
        gradients = {}
        losses = {}
        times = {"serial":[], "batched":[]}
        peaks = {"serial":[], "batched":[]}
        counts = {}
        for repeat in range(4):
            order = ("serial","batched") if repeat%2 == 0 else ("batched","serial")
            for mode in order:
                chat.model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                values = serial(chat,group) if mode=="serial" else backward_batch(chat,group,load_image)
                torch.cuda.synchronize()
                duration = time.perf_counter()-start
                if repeat:
                    times[mode].append(duration)
                    peaks[mode].append(torch.cuda.max_memory_allocated())
                else:
                    gradients[mode] = torch.cat([p.grad.detach().reshape(-1).cpu().double() for p in chat.trainable().values()])
                    losses[mode], *counts[mode] = values
        if counts["serial"] != counts["batched"] or counts["serial"][0] != 4:
            raise ValueError("Gradient audit did not use identical training tokens")
        a,b=gradients["serial"],gradients["batched"]
        result.append(dict(groups=[r["group"] for r in group],contexts=[r["task"] for r in group],
                           targets=counts["serial"][1],objective_delta=(losses["batched"]-losses["serial"])/4,
                           cosine=float((a@b)/(a.norm()*b.norm())),relative_l2=float((a-b).norm()/a.norm()),
                           seconds=times,peak_allocated=peaks))
    speed=median(sum(r["seconds"]["serial"][j] for r in result) /
                 sum(r["seconds"]["batched"][j] for r in result) for j in range(3))
    ok=all(r["cosine"]>.99 and abs(r["objective_delta"])<.025 for r in result) and speed>=1.05
    atom(OUT/"preflight.json",dict(bindings=bindings,rows=result,serial_over_batched=speed,passed=ok))
    return ok


def fit(rows, bindings, reference, first):
    chat=VisionChat("cuda")
    params=chat.trainable()
    opt=torch.optim.AdamW(params.values(),lr=4e-5,weight_decay=.01)
    statepath=PRIVATE/"state.pt"
    pos=steps=skipped=targets=0
    oldtime=mj=0
    if statepath.exists():
        record=torch.load(statepath,map_location="cpu",weights_only=True)
        if record["bindings"]!=bindings:
            raise ValueError("Batched checkpoint inputs changed")
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(record["weights"][k])
        opt.load_state_dict(record["optimizer"])
        pos,steps,skipped,targets,oldtime,mj=(record[k] for k in ("pos","steps","skipped","targets","seconds","mj"))
        torch.set_rng_state(record["rng"])
        torch.cuda.set_rng_state(record["cuda_rng"])
    torch.cuda.reset_peak_memory_stats()
    meter=snapshot()
    start=time.monotonic()
    while pos<len(rows):
        batch=rows[pos:pos+4]
        opt.zero_grad(set_to_none=True)
        objective,count,tokens=backward_batch(chat,batch,load_image)
        if count:
            for p in params.values():
                if p.grad is not None:
                    p.grad.div_(count)
            torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
            opt.param_groups[0]["lr"]=4e-5*min((steps+1)/32,1.)
            opt.step()
            steps+=1
        pos+=len(batch)
        targets+=tokens
        skipped+=len(batch)-count
        if steps%100==0 or pos==len(rows):
            data=dict(pos=pos,steps=steps,skipped=skipped,targets=targets,seconds=oldtime+time.monotonic()-start,
                      mj=cumulative(mj,meter))
            temp=statepath.with_suffix(".tmp")
            torch.save(dict(**data,bindings=bindings,weights={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),temp)
            temp.replace(statepath)
            atom(PRIVATE/"progress.json",data)
            print(json.dumps(data),flush=True)
    duration=oldtime+time.monotonic()-start
    energy=cumulative(mj,meter)
    peak=torch.cuda.max_memory_allocated()
    if (pos,steps,targets,skipped)!=(first["rows"],first["steps"],first["targets"],first["skipped"]):
        raise RuntimeError("Serial and batched training exposure differs")
    state=PRIVATE/"candidate.safetensors"
    chat.save(state)
    held=records(WORK/"test.jsonl")
    atom(OUT/"test.json",evaluate(chat,held,True))
    evaluate_pictures(chat,held,OUT/"printed.json",correctness)
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location("article_metrics","paper/visual-language/build.py")
    metrics=module_from_spec(spec)
    spec.loader.exec_module(metrics)
    trials={}
    for name, directory, files, seconds in (
        ("optical_serial",reference,("test-after.json","printed-after.json"),first["training_seconds"]),
        ("attention_only",PUBLIC/"attention-control",("test.json","printed.json"),
         json.loads((PUBLIC/"attention-control/result.json").read_text())["training_seconds"])):
        fit,printed=(json.loads((OUT/p).read_text()) for p in ("test.json","printed.json"))
        gold,printed_gold=(json.loads((directory/p).read_text()) for p in files)
        paired=metrics.compare(fit,gold,printed,printed_gold)
        near=paired["macro_bits"][2]<=.05 and paired["printed_f2"][1]>=-.03 and paired["visual_accuracy"][1]>=-1/48
        trials[name]=dict(paired=paired,near_parity=near,serial_over_batched=seconds/duration)
    atom(OUT/"result.json",dict(bindings=bindings,device=torch.cuda.get_device_name(),rows=pos,steps=steps,targets=targets,skipped=skipped,
              training_seconds=duration,training_board_kwh=energy/3.6e9 if energy is not None else None,
              peak_allocated=peak,candidate=checksum(state),comparisons=trials,
              files={p:checksum(OUT/p) for p in ("test.json","printed.json","preflight.json")}))


def main():
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    key=checksum(WORK/"train.jsonl")
    reference=PUBLIC/"rounds"/key
    first=json.loads((reference/"result.json").read_text())
    pin=WORK/"rounds"/key/"candidate.safetensors"
    if checksum(pin)!=first["candidate"]:
        raise ValueError("Primary optical adapter changed")
    bindings=dict(primary=checksum(reference/"result.json"),training=key,test=checksum(WORK/"test.jsonl"),
                  protocol=checksum(Path("research/vision-batched-training.md")),method=checksum(Path("radial/vision_batch.py")),
                  implementation=checksum(Path(__file__)),model=checksum(Path("radial/vision_chat.py")))
    torch.set_num_threads(2)
    rows=records(WORK/"train.jsonl")
    if not (OUT/"preflight.json").exists():
        torch.manual_seed(20261211)
        chat=VisionChat("cuda",pin)
        check(chat,rows,bindings)
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    pre=json.loads((OUT/"preflight.json").read_text())
    if pre["bindings"]!=bindings:
        raise ValueError("Preflight differs from the registered fit")
    if pre["passed"] and not (OUT/"result.json").exists():
        torch.manual_seed(20261211)
        fit(rows,bindings,reference,first)


if __name__=="__main__":
    with PROJECT_LOCK.open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        main()
