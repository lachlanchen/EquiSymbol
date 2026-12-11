"""Compare the real decoder and optimizer against lossless packed weights on one GPU."""
import gc
import json
from pathlib import Path
import time
import fcntl
import torch

from radial.vision_chat import VisionChat,PROMOTED
from radial.vision_lossless import load_exact
from radial.vision_weight_storage import resident_bytes
from research.chat_assets import checksum
from research.vision_data import WORK,atom,digest
from research.vision_paths import gpu_lock
from research.train_vision_chat import PUBLIC,records,load_image
from research.vision_printed_language import render


def tensor_hash(t):
    return digest(t.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())


def sample(chat,held):
    by={}
    for r in held:
        by.setdefault(r["task"],r)
    by["translation-pictured"]=by["translation"]
    out={}
    with torch.inference_mode():
        for kind,r in by.items():
            prompt,pic=r["prompt"],load_image(r)
            if kind=="translation-pictured":
                prompt,sentence=prompt.split("\n",1)
                pic=render(sentence)
            parts=([dict(type="image")] if pic else [])+[dict(type="text",text=prompt)]
            v=chat.generate([dict(role="user",content=parts)],[pic] if pic else [],100,pixels=True)
            import base64
            image=base64.b64decode(v.pop("predicted_ink_png"),validate=True)
            v["native_png_sha256"]=digest(image)
            (PUBLIC/"exact-storage"/f"{v['native_png_sha256']}.png").write_bytes(image)
            loss,n=chat.loss(prompt,pic,r["answer"])
            out[kind]=dict(group=r["group"],output=v,token_loss=float(loss),pixel_loss=float(chat.last_pixel_loss),
                           n=n,raster=chat.last_raster_counts)
    return out


def training(chat,train):
    params=chat.trainable()
    opt=torch.optim.AdamW(params.values(),lr=4e-5,weight_decay=.01)
    steps=[]
    torch.cuda.reset_peak_memory_stats()
    for i in range(8):
        rows=train[4*i:4*i+4]
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start=time.perf_counter()
        losses=[]
        for r in rows:
            value,n=chat.loss(r["prompt"],load_image(r),r["answer"])
            loss=value+.15*chat.last_pixel_loss
            (loss/4).backward()
            losses.append(dict(loss=float(loss.detach()),targets=n))
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        steps.append(dict(groups=[r["group"] for r in rows],losses=losses,norm=float(norm),seconds=elapsed,
            gradients={k:tensor_hash(v.grad) for k,v in params.items()},weights={k:tensor_hash(v) for k,v in params.items()},
            moments={k:[tensor_hash(opt.state[v][m]) for m in ("exp_avg","exp_avg_sq")] for k,v in params.items()}))
    return dict(steps=steps,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def main():
    root=PUBLIC/"exact-storage"
    root.mkdir(exist_ok=True)
    if (root/"result.json").exists():
        return
    d=json.loads((PUBLIC/"reference-books/decision.json").read_text())
    pin=d["candidate"] if d["accepted"] else d["parent"]
    if checksum(PROMOTED)!=pin:
        raise RuntimeError("The registered serving checkpoint changed")
    train=records(WORK/"train.jsonl")
    held=records(WORK/"test.jsonl")
    torch.set_num_threads(2)
    results={}
    for packed,label in ((False,"bf16"),(True,"exact")):
        torch.manual_seed(20261211)
        start=time.perf_counter()
        chat=load_exact("cuda",PROMOTED,True) if packed else VisionChat("cuda",PROMOTED)
        torch.cuda.synchronize()
        restore=time.perf_counter()-start
        size=resident_bytes(chat)
        answers=sample(chat,held)
        learn=training(chat,train)
        results[label]=dict(restore_s=restore,resident_bytes=size,packing=getattr(chat,"packing",None),
                            answers=answers,training=learn)
        atom(root/(label+".json"),results[label])
        print(label,size,learn["peak"],flush=True)
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    a,b=(results[k] for k in ("bf16","exact"))
    sa,sb=(r["training"]["steps"] for r in (a,b))
    same=all({k:v for k,v in x.items() if k!="seconds"}=={k:v for k,v in y.items() if k!="seconds"}
             for x,y in zip(sa,sb))
    answer_parity=a["answers"]==b["answers"]
    lower=b["training"]["peak"]<a["training"]["peak"]
    result=dict(weights=pin,protocol=checksum(Path("research/vision-exact-storage.md")),model=checksum(Path("radial/vision_lossless.py")),
        cuda=checksum(Path("radial/vision_lossless_cuda.py")),checker=checksum(Path(__file__)),packing=b["packing"],
        training_parity=same,free_and_score_parity=answer_parity,lower_peak=lower,
        qualified=same and answer_parity and lower,training_peak_ratio=b["training"]["peak"]/a["training"]["peak"],
        seconds_ratio=sum(r["seconds"] for r in sb)/sum(r["seconds"] for r in sa),
        files={f"{k}.json":checksum(root/(k+".json")) for k in results})
    atom(root/"result.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    with gpu_lock().open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
