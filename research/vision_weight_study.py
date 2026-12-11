"""Measure free answers, optical predictions and real adapter updates under int8 storage."""
import fcntl
import gc
import importlib.util
import json
from pathlib import Path
import time
from statistics import median

import torch
from radial.vision_chat import PROMOTED
from radial.vision_weight_storage import load_model, resident_bytes
from research.chat_assets import checksum
from research.train_vision_chat import PUBLIC, correctness, evaluate, load_image, records
from research.vision_data import WORK, atom
from research.vision_paths import gpu_lock
from research.vision_printed_language import evaluate_pictures

OUT = PUBLIC / "weight-storage"
LOCAL = WORK / "weight-storage"


def training(chat, train, name):
    params = chat.trainable()
    opt = torch.optim.AdamW(params.values(), lr=4e-5, weight_decay=.01)
    before = {k:p.detach().cpu().clone() for k,p in params.items()}
    groups = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(8):
        opt.zero_grad(set_to_none=True)
        tokens, total = 0, 0.
        rows = train[i*4:i*4+4]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for row in rows:
            value, length = chat.loss(row["prompt"], load_image(row), row["answer"])
            loss = value + .15 * chat.last_pixel_loss
            (loss/4).backward()
            total += float(loss.detach()) / 4
            tokens += length
        gradients = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        vector = torch.cat([p.grad.detach().flatten().cpu() for p in params.values()])
        torch.save(vector, LOCAL / f"{name}-gradient-{i}.pt")
        groups.append(dict(ids=[r["group"] for r in rows], tokens=tokens, loss=total,
                           seconds=elapsed, clip_norm=float(gradients)))
    changed = [k for k,p in params.items() if not torch.equal(before[k], p.detach().cpu())]
    if not changed:
        raise RuntimeError("Adam did not update any adapter parameter")
    return dict(groups=groups, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), updated=len(changed))


def main():
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    if (OUT/"result.json").exists():
        return
    torch.set_num_threads(2)
    parent = json.loads((PUBLIC/"retention/result.json").read_text())
    current = checksum(PROMOTED)
    if current != (parent["candidate"] if parent["promoted"] else parent["parent"]):
        raise ValueError("Unexpected deployed adapter")
    files = dict(primary=WORK/"test.jsonl", fresh=WORK/"trajectory-average/fresh.jsonl")
    data = json.loads((PUBLIC/"data.json").read_text())
    roster = json.loads((PUBLIC/"average/fresh-roster.json").read_text())
    pins = {k:checksum(p) for k,p in files.items()}
    if pins != dict(primary=data["test"]["sha256"], fresh=roster["manifest"]["sha256"]):
        raise ValueError("Pre-existing assessment sources changed")
    training_file = WORK/"train.jsonl"
    if checksum(training_file) != data["train"]["sha256"]:
        raise ValueError("Changed training supervision")
    bindings=dict(held=pins,training=data["train"]["sha256"],protocol=checksum(Path("research/vision-weight-storage.md")),
                  model=current,algorithm=checksum(Path("radial/vision_weight_storage.py")),measurement=checksum(Path(__file__)))
    measured={}
    for name in ("original","int8"):
        meta=OUT/(name+"-resources.json")
        if meta.exists():
            measured[name]=json.loads(meta.read_text())
            if measured[name]["bindings"]!=bindings:
                raise ValueError("Measurements were made on a different release")
            continue
        torch.manual_seed(20261211)
        start=time.perf_counter()
        chat=load_model("cuda", PROMOTED, packed=name=="int8")
        torch.cuda.synchronize()
        restore=time.perf_counter()-start
        resident=resident_bytes(chat)
        timings={}
        print(name,"ready",resident,flush=True)
        for split,path in files.items():
            rows=records(path)
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            atom(OUT/f"{name}-{split}.json", evaluate(chat,rows,True))
            evaluate_pictures(chat,rows,OUT/f"{name}-{split}-printed.json",correctness)
            torch.cuda.synchronize()
            timings[split]=dict(seconds=time.perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated())
            print(name,split,timings[split],flush=True)
        updates=training(chat,records(training_file),name)
        measured[name]=dict(bindings=bindings,restore_s=restore,resident_bytes=resident,
                            assessments=timings,training=updates,device=torch.cuda.get_device_name())
        atom(meta,measured[name])
        del chat
        gc.collect()
        torch.cuda.empty_cache()

    spec=importlib.util.spec_from_file_location("paper_metrics","paper/visual-language/build.py")
    metrics=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    contrasts={}
    for split in files:
        paths=[OUT/f"{model}-{split}{suffix}.json" for suffix in ("","-printed") for model in ("int8","original")]
        contrasts[split]=metrics.compare(*(json.loads(p.read_text()) for p in paths))
    original,packed=(measured[k]["training"] for k in ("original","int8"))
    cosines=[]
    for i,(o,q) in enumerate(zip(original["groups"],packed["groups"])):
        if (o["ids"],o["tokens"])!=(q["ids"],q["tokens"]):
            raise ValueError("Gradient source mismatch")
        a,b=(torch.load(LOCAL/f"{n}-gradient-{i}.pt",weights_only=True).double() for n in ("original","int8"))
        cosines.append(float(a@b/(a.norm()*b.norm())))
    peak_ratio=packed["peak_allocated"]/original["peak_allocated"]
    time_ratio=sum(r["seconds"] for r in packed["groups"])/sum(r["seconds"] for r in original["groups"])
    gates=dict(memory=peak_ratio<=.85,time=time_ratio<=2)
    for label,c in contrasts.items():
        gates[label]=bool(c["macro_bits"][2]<=.05 and c["printed_f2"][1]>=-.03 and c["visual_accuracy"][1]>=-1/48)
    atom(OUT/"result.json",dict(bindings=bindings,contrasts=contrasts,resources=measured,training_peak_ratio=peak_ratio,
        training_time_ratio=time_ratio,gradient_cosines=cosines,gate=gates,qualified=all(gates.values()),
        files={p.name:checksum(p) for p in OUT.glob("*.json") if p.name!="result.json"}))


if __name__=="__main__":
    with gpu_lock().open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
