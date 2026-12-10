"""Train two matched scratch predictors sequentially on one visible GPU."""
from pathlib import Path
import json
import math
import os
import time

import numpy as np
import torch
from safetensors.torch import save_file

from radial.story import StoryLM, CONTEXT
from research.chat_assets import checksum
from research.story.data import ROOT, OUT, Codec, BOUNDARY

BATCH, STEPS = 32,8192
ARMS = ("radial","flat")
SEED = 20261210


def write(path, data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def release(model,folder,codec_path,step):
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/"story.safetensors"
    tmp=dest.with_suffix(".tmp")
    save_file({k:v.detach().cpu().half().contiguous() for k,v in model.state_dict().items()},str(tmp))
    tmp.replace(dest)
    (folder/"codec.json").write_bytes(codec_path.read_bytes())
    write(folder/"release.json",dict(step=step,arm=model.arm,parameters=sum(p.numel() for p in model.parameters()),
        files={p.name:checksum(p) for p in (dest,folder/"codec.json")}))


@torch.no_grad()
def development(model,blocks):
    model.eval()
    loss=0.
    count=0
    for batch in blocks.split(8):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            values=model.losses(batch[:,:-1],batch[:,1:])
        loss+=float(values.sum())
        count+=values.numel()
    model.train()
    return loss/count


def run():
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one GPU")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    corpus=json.loads((OUT/"corpus.json").read_text())
    for k,p in (("train_sha256",ROOT/"train.u16"),("codec_sha256",ROOT/"codec.json")):
        if corpus[k]!=checksum(p):
            raise ValueError(k)
    values=np.memmap(ROOT/"train.u16",dtype="<u2",mode="r")
    settings=json.loads((ROOT/"codec.json").read_text())
    codec=Codec(settings["words"])
    dev=json.loads((ROOT/"dev.json").read_text())
    assert [r["sha256"] for r in dev]==corpus["panels"]["dev"]
    dev_sequence=np.asarray([t for r in dev for t in [BOUNDARY,*codec.encode(r["text"])]])
    dv=torch.tensor(dev_sequence[:len(dev_sequence)//257*257].reshape(-1,257),device="cuda")
    models={}
    for arm in ARMS:
        torch.manual_seed(SEED)
        models[arm]=StoryLM(settings["layout"],arm).cuda()
    optim={a:torch.optim.AdamW(m.parameters(),lr=.0006,betas=(.9,.95),fused=True) for a,m in models.items()}
    num_blocks=(len(values)-1)//CONTEXT
    assert num_blocks>=BATCH
    n_steps_epoch=num_blocks//BATCH
    order=None
    last_epoch=None
    start=0
    gpu_seconds=dict.fromkeys(ARMS,0.)
    curve=[]
    checkpoint=ROOT/"resume.pt"
    pins={p:checksum(Path(p)) for p in ("research/story/train.py","radial/story.py","radial/block.py","evidence/story/corpus.json")}
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert ck["pins"]==pins
        start=ck["step"]; curve=ck["curve"]; gpu_seconds=ck["gpu_seconds"]
        for arm in ARMS:
            models[arm].load_state_dict(ck[arm]["weights"])
            optim[arm].load_state_dict(ck[arm]["optimizer"])
        del ck
    else:
        curve.append(dict(step=0,development_nats={a:development(m,dv) for a,m in models.items()}))
    clocks={a:(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for a in ARMS}
    print("START",start,"of",STEPS,"train tokens",len(values),flush=True)
    for step in range(start+1,STEPS+1):
        epoch,within=divmod(step-1,n_steps_epoch)
        if last_epoch!=epoch:
            order=np.random.default_rng(SEED+epoch).permutation(num_blocks)
            last_epoch=epoch
        starts=CONTEXT*order[within*BATCH:(within+1)*BATCH]
        cpu=np.asarray(values[starts[:,None]+np.arange(CONTEXT+1)],dtype=np.int64)
        batch=torch.from_numpy(cpu).cuda()
        lr=.0006*min(step/200,1.)*(.1+.9*(1+math.cos(math.pi*max(0,step-200)/(STEPS-200)))/2)
        for arm in ARMS if step%2 else reversed(ARMS):
            model=models[arm]; optimizer=optim[arm]
            first,last=clocks[arm]
            first.record()
            optimizer.param_groups[0]["lr"]=lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model.losses(batch[:,:-1],batch[:,1:]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            last.record();last.synchronize()
            gpu_seconds[arm]+=first.elapsed_time(last)/1000
        if step%32==0:
            write(ROOT/"progress.json",dict(step=step,total=STEPS,tokens_per_arm=step*BATCH*CONTEXT,gpu_seconds=gpu_seconds,
                                           updated=time.time(),latest_development=curve[-1]))
        if step%256==0:
            point=dict(step=step,development_nats={a:development(m,dv) for a,m in models.items()})
            curve.append(point)
            state={a:dict(weights=m.state_dict(),optimizer=optim[a].state_dict()) for a,m in models.items()}
            tmp=checkpoint.with_suffix(".tmp")
            torch.save(dict(step=step,pins=pins,curve=curve,gpu_seconds=gpu_seconds,**state),tmp)
            os.replace(tmp,checkpoint)
            release(models["radial"],ROOT/"preview",ROOT/"codec.json",step)
            print(step,point,gpu_seconds,flush=True)
    for arm in ARMS:
        release(models[arm],ROOT/("final-"+arm),ROOT/"codec.json",STEPS)
    write(OUT/"fit.json",dict(steps=STEPS,trained_tokens_per_arm=STEPS*BATCH*CONTEXT,device=torch.cuda.get_device_name(),
                  cuda_peak=torch.cuda.max_memory_allocated(),gpu_seconds=gpu_seconds,curve=curve,pins=pins,
                  releases={a:json.loads((ROOT/("final-"+a)/"release.json").read_text()) for a in ARMS}))


if __name__=="__main__":
    run()
