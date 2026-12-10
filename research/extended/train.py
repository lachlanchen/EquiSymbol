"""Run a resumable full-corpus paired comparison on a single CUDA device."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from radial.story import CONTEXT, StoryLM
from radial.story_common import CommonExitLM
from research.chat_assets import checksum
from research.extended.data import OUT, ROOT
from research.story.data import BOUNDARY, Codec
from research.story.train import development, release, write

STEPS, BATCH, SEED = 65536, 32, 20261211


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose a single GPU")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    corpus = json.loads((OUT / "corpus.json").read_text())
    for filename, field in (("train.u16", "train_sha256"), ("codec.json", "codec_sha256")):
        assert checksum(ROOT / filename) == corpus[field]
    cfg = json.loads((ROOT / "codec.json").read_text())
    codec = Codec(cfg["words"])
    rows = json.loads((ROOT / "dev.json").read_text())
    assert [r["sha256"] for r in rows] == corpus["panels"]["dev"]
    data = np.array([i for r in rows for i in [BOUNDARY, *codec.encode(r["text"])]])
    dv = torch.tensor(data[:len(data)//257*257].reshape(-1, 257), device="cuda")
    raw = np.memmap(ROOT / "train.u16", dtype="<u2", mode="r")
    blocks = (len(raw)-1)//CONTEXT
    per_epoch = blocks//BATCH
    models = {}
    torch.manual_seed(SEED)
    models["radial"] = CommonExitLM(cfg["layout"]).cuda()
    torch.manual_seed(SEED)
    models["flat"] = StoryLM(cfg["layout"], "flat").cuda()
    opts = {a: torch.optim.AdamW(m.parameters(), lr=.0006, betas=(.9,.95), fused=True) for a,m in models.items()}
    timers = {a: (torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for a in models}
    sources = ["research/extended/train.py","research/extended/data.py","research/extended/protocol.md",
               "radial/story_common.py","radial/story.py","radial/block.py","research/story/train.py",
               "research/story/data.py","evidence/extended/corpus.json"]
    pins = {p: checksum(Path(p)) for p in sources}
    saved = ROOT / "resume.pt"
    start = 0
    elapsed = dict.fromkeys(models, 0.)
    active = 0.
    if saved.exists():
        ck = torch.load(saved, map_location="cpu", weights_only=True)
        assert ck["pins"] == pins
        start, elapsed, curve, active = ck["step"], ck["gpu_seconds"], ck["curve"], ck["active_seconds"]
        for a,m in models.items():
            m.load_state_dict(ck[a]["weights"])
            opts[a].load_state_dict(ck[a]["optimizer"])
        del ck
    else:
        curve = [{"step":0,"development_nats":{a:development(m,dv) for a,m in models.items()}}]
    tick = time.monotonic()
    previous_epoch = None
    for step in range(start+1,STEPS+1):
        epoch,within = divmod(step-1,per_epoch)
        if previous_epoch != epoch:
            order = np.random.default_rng(SEED+epoch).permutation(blocks)
            previous_epoch = epoch
        starts = order[within*BATCH:(within+1)*BATCH] * CONTEXT
        batch = torch.tensor(np.asarray(raw[starts[:,None]+np.arange(CONTEXT+1)],dtype=np.int64),device="cuda")
        lr = .0006*min(step/400,1.)*(.1+.9*(1+math.cos(math.pi*max(0,step-400)/(STEPS-400)))/2)
        for a in (("radial","flat") if step%2 else ("flat","radial")):
            model, opt = models[a], opts[a]
            first,last = timers[a]
            first.record()
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = model.losses(batch[:,:-1],batch[:,1:]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            last.record()
            last.synchronize()
            elapsed[a] += first.elapsed_time(last)/1000
        if step%128 == 0:
            write(ROOT/"progress.json",dict(step=step,total=STEPS,tokens_per_arm=step*BATCH*CONTEXT,
                  gpu_seconds=elapsed,active_seconds=active+time.monotonic()-tick,latest_development=curve[-1]))
        if step%1024 == 0:
            point = {"step":step,"development_nats":{a:development(m,dv) for a,m in models.items()}}
            curve.append(point)
            state = {a:dict(weights=m.state_dict(),optimizer=opts[a].state_dict()) for a,m in models.items()}
            tmp = saved.with_suffix(".tmp")
            torch.save(dict(step=step,pins=pins,curve=curve,gpu_seconds=elapsed,active_seconds=active+time.monotonic()-tick,**state),tmp)
            os.replace(tmp,saved)
            print(step,point,elapsed,flush=True)
    for a,m in models.items():
        release(m,ROOT/("final-"+a),ROOT/"codec.json",STEPS)
    write(OUT/"fit.json",dict(steps=STEPS,trained_tokens_per_arm=STEPS*BATCH*CONTEXT,seed=SEED,
          device=torch.cuda.get_device_name(),cuda_peak=torch.cuda.max_memory_allocated(),gpu_seconds=elapsed,
          active_seconds=active+time.monotonic()-tick,curve=curve,pins=pins,
          releases={a:json.loads((ROOT/("final-"+a)/"release.json").read_text()) for a in models}))


if __name__ == "__main__":
    main()
