"""Generate four paired zero-shot answer streams from a sealed external panel."""
import argparse
import gc
import gzip
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from radial.long_vision import LongVisionChat
from radial.vision_chat import BASE
from research.public_qa_data import OUT, WORK, sha, write

CONTROLS = Path("models/vision-chat/controls")
STOCK = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
TRAINED = "db3f45ca11267e3e6e8a9722a5c4b8e268bbbb685c239410ee7651867dedfadd"
ARMS = {"stock": BASE/"model.safetensors", "release3000": CONTROLS/"long-vision-3000.safetensors",
        "trained5760": WORK/"trained.safetensors", "half5760": WORK/"half.safetensors"}
CAPS = {"xquad":64, "xquad_image":64, "mgsm":256, "arc":16}


def seal():
    if sha(ARMS["trained5760"]) != TRAINED or sha(ARMS["stock"]) != STOCK:
        raise ValueError("Unexpected trained checkpoint or backbone")
    x = load_file(str(ARMS["trained5760"]))
    changed = []
    for k, value in x.items():
        if ((k.startswith("model.language_model.") and k.endswith(".up.weight")) or
                k in {"model.language_model.embed_tokens.visual.weight","lm_head.group.weight",
                      "lm_head.slot.weight","lm_head.gain"}):
            changed.append(k)
            value.mul_(0.5)
    if len(changed) != 52:
        raise ValueError(changed)
    save_file(x,str(ARMS["half5760"]))
    write(OUT/"checkpoints.json",dict(weights={k:sha(p) for k,p in ARMS.items()}, scaled=changed,
          training_step=5760, training_state=sha(WORK/"training-state.json"),
          reservation=sha(OUT/"reservation.json"), runner=sha(__file__), protocol=sha(OUT/"protocol.md")))


def load(arm):
    if arm=="stock":
        model=Qwen3VLForConditionalGeneration.from_pretrained(BASE,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
        proc=AutoProcessor.from_pretrained(BASE,local_files_only=True)
        proc.image_processor.size={"shortest_edge":4096,"longest_edge":384*1024}
    else:
        chat=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",ARMS[arm])
        model,proc=chat.model.eval(),chat.processor
    proc.tokenizer.padding_side="left"
    return model,proc


@torch.inference_mode()
def generate(model, proc, rows):
    started=time.monotonic()
    prompts, images=[],[]
    for r in rows:
        content=[]
        if "image" in r:
            if sha(r["image"])!=r["image_sha"]:
                raise ValueError(r["image"])
            with Image.open(r["image"]) as im:
                images.append(im.convert("RGB"))
            content.append({"type":"image"})
        content.append({"type":"text","text":r["prompt"]})
        prompts.append(proc.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True))
    inp=proc(text=prompts,images=images or None,return_tensors="pt",padding=True).to("cuda")
    if inp.input_ids.shape[1]>4096:
        raise ValueError("Input exceeds the product context limit")
    cap=CAPS[rows[0]["task"]]
    out=model.generate(**inp,do_sample=False,max_new_tokens=cap)
    ids=out[:,inp.input_ids.shape[1]:].cpu().tolist()
    stops=model.generation_config.eos_token_id
    stops={stops} if isinstance(stops,int) else set(stops)
    result=[]
    for r,seq in zip(rows,ids,strict=True):
        end=next((i for i,t in enumerate(seq) if t in stops),None)
        seq=seq if end is None else seq[:end+1]
        result.append(dict(id=r["id"],task=r["task"],ids=seq,
               reply=proc.tokenizer.decode(seq,skip_special_tokens=True).strip(),stop="cap" if end is None else "eos"))
    return result,time.monotonic()-started


def run():
    from research.vision_paths import gpu_lock
    import fcntl
    lock=gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pin=json.loads((OUT/"checkpoints.json").read_bytes())
    if sha(__file__)!=pin["runner"] or sha(OUT/"reservation.json")!=pin["reservation"]:
        raise ValueError("Generation registration changed")
    rows=json.loads((WORK/"inputs.json").read_bytes())
    reservation=json.loads((OUT/"reservation.json").read_bytes())
    if sha(WORK/"inputs.json")!=reservation["inputs"] or [r["id"] for r in rows]!=reservation["ids"]:
        raise ValueError("External panel changed")
    timings={}
    for arm,path in ARMS.items():
        if sha(path)!=pin["weights"][arm]:
            raise ValueError(arm)
        completed=OUT/(arm+".jsonl.gz")
        timing=OUT/(arm+".timing.json")
        if completed.exists() and timing.exists():
            timing_data=json.loads(timing.read_bytes())
            if timing_data["archive"]!=sha(completed) or timing_data["pin"]!=sha(OUT/"checkpoints.json"):
                raise ValueError("Stale partial run")
            timings[arm]=timing_data
            continue
        start=time.monotonic()
        model,proc=load(arm)
        load_seconds=time.monotonic()-start
        torch.cuda.reset_peak_memory_stats()
        answers, times, parity=[],{},{}
        for task,cap in CAPS.items():
            group=sorted((r for r in rows if r["task"]==task),key=lambda r:len(r["prompt"]))
            size=4 if task=="xquad_image" else 12
            total=0
            for i in range(0,len(group),size):
                batch,sec=generate(model,proc,group[i:i+size])
                answers.extend(batch)
                total+=sec
            times[task]=total
            # Serving is normally singleton. Preserve any numerical decoding change.
            probe=next(r for r in rows if r["task"]==task)
            single,_=generate(model,proc,[probe])
            batched=next(a for a in answers if a["id"]==probe["id"])
            parity[task]=dict(id=probe["id"],identical=single[0]["ids"]==batched["ids"],singleton=single[0])
            print(arm,task,len(group),round(total,2),flush=True)
        byid={a["id"]:a for a in answers}
        if len(byid)!=len(rows):
            raise ValueError("Incomplete responses")
        encoded="".join(json.dumps(byid[r["id"]],ensure_ascii=False)+"\n" for r in rows).encode()
        tmp=completed.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(encoded,mtime=0))
        tmp.replace(completed)
        timings[arm]=dict(pin=sha(OUT/"checkpoints.json"),archive=sha(completed),load_seconds=load_seconds,
            generation_seconds=times,peak_allocated=torch.cuda.max_memory_allocated(),singleton_checks=parity)
        write(timing,timings[arm])
        del model,proc
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT/"freeze.json",dict(checkpoints=sha(OUT/"checkpoints.json"),answers={a:t["archive"] for a,t in timings.items()},
          timings={a:sha(OUT/(a+".timing.json")) for a in timings},device=torch.cuda.get_device_name(),torch=torch.__version__))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["seal","run"])
    args=parser.parse_args()
    (seal if args.action=="seal" else run)()
