"""Run the native backbone alone, with deterministic batches and atomic continuation."""
import fcntl
import math
import os
import signal
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from radial.native_glyph import ASSETS, NativeGlyphLM, codec
from research.native_glyph_data import (BATCH, WINDOW, SEED, TEXT_SLOTS, OLD, PUBLIC, RUN,
    Sources, held_number, number_image, OCR_PROMPT, put, read, sha)
from research.vision_paths import gpu_lock

HALT = False
MAX_SECONDS = 7*24*3600


def stop(*_):
    global HALT
    HALT = True


def device_batch(x,y,pic):
    return x.cuda(), y.cuda(), None if pic is None else pic.cuda()


@torch.inference_mode()
def evaluate(model,data,step):
    model.eval()
    losses = []
    for first in range(0,64,8):
        batch = np.stack([data.dev[i*1024:i*1024+WINDOW+1] for i in range(first,first+8)])
        t = torch.from_numpy(batch.astype(np.int64)).cuda()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            nll,_ = model.loss(t[:,:-1],t[:,1:])
        losses.append(float(nll))
    tests = sorted((str(n) for n in range(100,1000) if held_number(str(n))),
                   key=lambda s: __import__('hashlib').sha256(("dev/"+s).encode()).digest())[:32]
    answers = []
    for i,number in enumerate(tests):
        pic = number_image(number,i%6)
        output,_ = model.reply(data.tok,[("user",OCR_PROMPT)],pic,8)
        answers.append(dict(target=number,**output))
    free = []
    for q in ("太阳为什么会升起？","Translate into English: 明天一起去图书馆。","What is the difference between rain and snow?"):
        output,_ = model.reply(data.tok,[("user",q)],limit=40)
        free.append(dict(prompt=q,**output))
    held = read(OLD/"development.json")
    from PIL import Image
    for task in ("formation","chart","science"):
        row = next(r for r in held if r["task"]==task)
        path = row.get("path") or str(OLD.parent/"images"/row["image"])
        with Image.open(path) as im:
            reply,_ = model.reply(data.tok,[("user",row["prompt"])],im,48)
        free.append(dict(task=task,prompt=row["prompt"],target=row["answer"],source=sha(path),**reply))
    result = dict(step=step,dev_tokens=64*WINDOW,dev_nll_nats=sum(losses)/len(losses),
                ocr_n=32,ocr_exact=sum(a["text"]==a["target"] and a["stop"]=="eos" for a in answers),
                swapped_exact=sum(a["text"]==tests[(i+1)%len(tests)] and a["stop"]=="eos" for i,a in enumerate(answers)),
                ocr=answers,free=free)
    put(RUN/f"dev-{step:08d}.json",result)
    print("Evaluation",step,result["dev_nll_nats"],result["ocr_exact"],flush=True)
    model.train()


def portable(model, step):
    temp = RUN/"preview.tmp"
    state = {k:v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous()
             for k,v in model.state_dict().items()}
    save_file(state,str(temp),metadata={"step":str(step),"model":"EquiSymbol Native Glyph LM","initialization":"random"})
    temp.replace(RUN/"preview.safetensors")


def train():
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Bind one physical GPU before launching")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    RUN.mkdir(parents=True,exist_ok=True)
    data = Sources(codec())
    sources = read(PUBLIC/"sources.json")
    assert sources["tokenizer"]==sha(ASSETS/"tokenizer.json") and sources["alphabet"]==sha(ASSETS/"alphabet.npy")
    model = NativeGlyphLM()
    model.alphabet.copy_(torch.from_numpy(np.load(ASSETS/"alphabet.npy",allow_pickle=False)))
    model.cuda().train()
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,betas=(.9,.95),weight_decay=.1,fused=True)
    limit = math.ceil(2*data.blocks/(len(TEXT_SLOTS)*BATCH))*10
    paths = [Path(__file__), Path("radial/native_glyph.py"), Path("radial/block.py"),Path("research/native_glyph_data.py"),PUBLIC/"sources.json"]
    binding = {str(p):sha(p) for p in paths}
    state = dict(step=0,targets=0,domains={},active_seconds=0.)
    ckpt = RUN/"optimizer.pt"
    if ckpt.exists():
        obj = torch.load(ckpt,map_location="cpu",weights_only=True)
        if obj["binding"]!=binding:
            raise ValueError("Source or architecture changed since the checkpoint")
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
        state=obj["state"]
        del obj
    start=time.monotonic()
    carried=state["active_seconds"]
    counts=Counter(state["domains"])
    def elapsed():
        return carried+time.monotonic()-start
    def save():
        state.update(domains=dict(counts),active_seconds=elapsed())
        tmp=ckpt.with_suffix(".tmp")
        torch.save(dict(binding=binding,model=model.state_dict(),optimizer=opt.state_dict(),state=state),tmp)
        tmp.replace(ckpt)
        portable(model,state["step"])
        put(RUN/"checkpoint.json",dict(**state,optimizer=sha(ckpt),weights=sha(RUN/"preview.safetensors")))
    put(RUN/"owner.json",dict(pid=os.getpid(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],gpu_name=torch.cuda.get_device_name(),
        parameters=params,config=asdict(model.cfg),max_steps=limit,max_seconds=MAX_SECONDS,seed=SEED,binding=binding))
    print("Native random-initialized model",params,"parameters; resumed at",state["step"],flush=True)
    if state["step"]==0:
        evaluate(model,data,0)
    for step in range(state["step"]+1,limit+1):
        if HALT or elapsed()>=MAX_SECONDS:
            break
        batch,domain=data.batch(step)
        x,y,pic=device_batch(*batch)
        lr=.00065*min(1.,step/250)*(.15+.85*(1+math.cos(math.pi*step/limit))/2.)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            nll,ink=model.loss(x,y,pic)
            loss=nll+.12*ink
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        n=int((y>=0).sum())
        counts[domain]+=n
        state.update(step=step,targets=state["targets"]+n)
        if step in (1,10) or step%100==0:
            record=dict(state,domains=dict(counts),active_seconds=elapsed(),last_domain=domain,lr=lr,
                last_nll=float(nll.detach()),ink_loss=float(ink.detach()),grad_norm=float(grad),peak_cuda_bytes=torch.cuda.max_memory_allocated())
            put(RUN/"progress.json",record)
            print(step,state["targets"],domain,float(nll.detach()),flush=True)
        if step in (64,256) or step%1000==0:
            save()
        if step in (256,1000,2000) or step%5000==0:
            evaluate(model,data,step)
    save()
    complete=state["step"]==limit or elapsed()>=MAX_SECONDS
    if complete and not (RUN/f"dev-{state['step']:08d}.json").exists():
        evaluate(model,data,state["step"])
    put(RUN/"exit.json",dict(complete=complete,stopped_by_signal=HALT,**state))


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    index=int(os.environ["EQUISYMBOL_TRAIN_GPU"])
    with gpu_lock().with_name(f"ilm_gpu{index}.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train()
