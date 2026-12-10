"""Train the prespecified parameter-budget-matched flat softmax control."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from radial.story import CONTEXT, generate
from research.chat_assets import checksum
from research.extended.data import OUT, ROOT
from research.extended.external_eval import by_task, compare, fact
from research.extended.probes import cases, digest
from research.extended.train import BATCH, SEED, STEPS
from research.story.data import BOUNDARY, Codec, key
from research.story.evaluate import PROMPTS, measure
from research.story.train import development, release, write
from research.sweep import wikipedia

from radial.story_capacity import CapacityFlat


def main():
    assert torch.cuda.device_count()==1
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    meta=json.loads((OUT/"corpus.json").read_text())
    assert meta["train_sha256"]==checksum(ROOT/"train.u16") and meta["codec_sha256"]==checksum(ROOT/"codec.json")
    pins={p:checksum(Path(p)) for p in ["research/extended/capacity.py","research/extended/capacity-protocol.md",
          "research/extended/train.py","radial/story.py","radial/story_capacity.py","radial/block.py","evidence/extended/corpus.json"]}
    cfg=json.loads((ROOT/"codec.json").read_text())
    codec=Codec(cfg["words"])
    dev=json.loads((ROOT/"dev.json").read_text())
    assert [key(v["text"]) for v in dev]==meta["panels"]["dev"]
    seq=np.array([t for r in dev for t in [BOUNDARY,*codec.encode(r["text"])]])
    dv=torch.tensor(seq[:len(seq)//257*257].reshape(-1,257),device="cuda")
    raw=np.memmap(ROOT/"train.u16",dtype="<u2",mode="r")
    blocks=(len(raw)-1)//CONTEXT
    torch.manual_seed(SEED)
    model=CapacityFlat(cfg["layout"]).cuda()
    assert sum(p.numel() for p in model.parameters())==10550272
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,betas=(.9,.95),fused=True)
    saved=ROOT/"capacity-resume.pt"
    start=0; elapsed=active=0.
    if saved.exists():
        ck=torch.load(saved,map_location="cpu",weights_only=True)
        assert ck["pins"]==pins
        start,curve,elapsed,active=ck["step"],ck["curve"],ck["gpu_seconds"],ck["active_seconds"]
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        del ck
    else:
        curve=[{"step":0,"nats":development(model,dv)}]
    previous=None
    first,last=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    tick=time.monotonic()
    for step in range(start+1,STEPS+1):
        epoch,j=divmod(step-1,blocks//BATCH)
        if previous!=epoch:
            order=np.random.default_rng(SEED+epoch).permutation(blocks)
            previous=epoch
        starts=order[j*BATCH:(j+1)*BATCH]*CONTEXT
        batch=torch.tensor(np.asarray(raw[starts[:,None]+np.arange(CONTEXT+1)],dtype=np.int64),device="cuda")
        first.record()
        opt.param_groups[0]["lr"]=.0006*min(step/400,1.)*(.1+.9*(1+math.cos(math.pi*max(0,step-400)/(STEPS-400)))/2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model.losses(batch[:,:-1],batch[:,1:]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();last.record();last.synchronize()
        elapsed+=first.elapsed_time(last)/1000
        if step%1024==0:
            curve.append({"step":step,"nats":development(model,dv)})
            active_total=active+time.monotonic()-tick
            ck=dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),curve=curve,
                    gpu_seconds=elapsed,active_seconds=active_total,pins=pins)
            torch.save(ck,saved.with_suffix(".tmp"));os.replace(saved.with_suffix(".tmp"),saved)
            write(ROOT/"capacity-progress.json",{"step":step,"gpu_seconds":elapsed,"active_seconds":active_total,"dev":curve[-1]})
    folder=ROOT/"final-capacity"
    release(model,folder,ROOT/"codec.json",STEPS)
    receipt=json.loads((folder/"release.json").read_text())
    receipt["arm"]="capacity-flat"
    write(folder/"release.json",receipt)
    write(OUT/"capacity-fit.json",dict(release=receipt,steps=STEPS,targets=STEPS*BATCH*CONTEXT,
          device=torch.cuda.get_device_name(),gpu_seconds=elapsed,active_seconds=active+time.monotonic()-tick,
          cuda_peak=torch.cuda.max_memory_allocated(),curve=curve,pins=pins))
    # Score the serialized FP16 weights with the same float32 device policy as the other final checkpoints.
    from safetensors.torch import load_file
    torch.set_float32_matmul_precision("highest")
    model.load_state_dict(load_file(str(folder/"story.safetensors")))
    model.eval()
    texts=[r["text"] for r in json.loads((ROOT/"test.json").read_text())]
    n=len(texts)
    wiki=[text.encode()[:512].decode(errors="ignore") for _,_,text in wikipedia(Path(".local/wiki"))["valid"] if len(text.encode())>=512]
    wiki=list(dict.fromkeys(wiki))[:64]
    import hashlib
    original=json.loads((OUT/"test.json").read_text())
    assert [hashlib.sha256(s.encode()).hexdigest() for s in texts+wiki]==original["ids"][:n]+original["ids"][2*n:]
    rows=measure(model,codec.encode,codec.decode,BOUNDARY,texts+wiki)
    answers=[dict(prompt=p,**generate(model,codec,p,23,100,.8)) for p in PROMPTS]
    with torch.inference_mode():
        probes=[fact(model,codec.encode,codec.decode,BOUNDARY,{BOUNDARY},item) for item in cases()]
    write(OUT/"capacity.json",dict(rows=rows,samples=answers,
          facts=dict(probe_sha256=digest(),rows=probes,scores=by_task(probes)),primary_test_sha256=checksum(OUT/"test.json"),
          stories=compare(original["arms"]["radial"][:n],rows[:n],texts),wiki=compare(original["arms"]["radial"][2*n:],rows[n:],wiki)))


if __name__=="__main__":
    main()
