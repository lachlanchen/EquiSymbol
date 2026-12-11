"""Check real singleton decoding, complete logit tensors and fresh pictured reading."""
import fcntl
import gc
import gzip
import hashlib
import json
import os
import time
import torch
from PIL import Image
from radial.long_vision import LongVisionChat
from radial.visual_residual import VisualResidualChat
from research.public_qa_data import OUT as FIRST,WORK,data,page,rank,sha,write
from research.public_qa_run import CONTROLS,generate,load
from research.public_qa_score import grade,paired
from research.table_reasoning_data import ROOT as TABLE
from research.vision_paths import gpu_lock
from pathlib import Path

OUT=Path("evidence/visual-residual-v1")
LOCAL=WORK/"visual-residual"
def prep():
    LOCAL.mkdir(exist_ok=True)
    blocked=json.loads((FIRST/"overlap.json").read_bytes())["matches"]
    used=set(json.loads((FIRST/"reservation.json").read_bytes())["ids"])
    pool=sorted((r for r in data() if r["task"]=="xquad" and r["id"] not in used and r["id"] not in blocked),key=lambda r:rank(r["id"]))
    fresh=[];refs={}
    for r in pool[:48]:
        path=LOCAL/(r["id"].split("/")[1]+".png");page(r["passage"]).save(path)
        fresh.append(dict(id=r["id"],task="xquad_image",image=str(path),image_sha=sha(path),prompt="问题："+r["question"]+"\n请仅用原文中最短的连续片段回答。"))
        refs[r["id"]]=r["gold"]
    assert len(fresh)==48
    write(LOCAL/"fresh.json",fresh);write(LOCAL/"refs.json",refs)
    write(OUT/"registration.json",dict(ids=[r["id"] for r in fresh],inputs=sha(LOCAL/"fresh.json"),references=sha(LOCAL/"refs.json"),
        code=sha("radial/visual_residual.py"),weight=sha(TABLE/"table.safetensors"),checker=sha(__file__),protocol=sha(OUT/"protocol.md")))

@torch.inference_mode()
def run():
    pin=json.loads((OUT/"registration.json").read_bytes());assert sha(LOCAL/"fresh.json")==pin["inputs"] and sha(TABLE/"table.safetensors")==pin["weight"]
    assert sha("radial/visual_residual.py")==pin["code"] and sha(__file__)==pin["checker"]
    fresh=json.loads((LOCAL/"fresh.json").read_bytes())
    old=json.loads((WORK/"inputs.json").read_bytes())
    probes=[]
    for task in ["xquad","mgsm","arc"]:
        probes.extend([next(r for r in old if r["task"]==task),fresh[len(probes)//2]])
    arms={};parity={}
    for arm in ["stock","table","conditioned"]:
        if arm=="stock":model,proc=load("stock")
        else:
            cls=VisualResidualChat if arm=="conditioned" else LongVisionChat
            chat=cls("cuda",CONTROLS/"natural-formation.safetensors",TABLE/"table.safetensors")
            model,proc=chat.model.eval(),chat.processor
        proc.tokenizer.padding_side="left"
        checks={}
        for r in probes:
            if arm=="stock" and "image" in r or arm=="table" and "image" not in r:continue
            imgs=[];content=[]
            if "image" in r:
                with Image.open(r["image"]) as im:imgs=[im.convert("RGB")]
                content.append({"type":"image"})
            content.append({"type":"text","text":r["prompt"]})
            t=proc.apply_chat_template([dict(role="user",content=content)],tokenize=False,add_generation_prompt=True)
            inp=proc(text=[t],images=imgs or None,return_tensors="pt").to("cuda")
            logits=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1].contiguous()
            answer,_=generate(model,proc,[r])
            checks[r["id"]]=dict(logits_sha256=hashlib.sha256(logits.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                                tokens=answer[0]["ids"],stop=answer[0]["stop"],vocabulary=logits.numel())
        parity[arm]=checks
        if arm!="table":
            output=[]
            for i in range(0,len(fresh),4):
                a,_=generate(model,proc,fresh[i:i+4]);output.extend(a)
            path=OUT/(arm+".jsonl.gz")
            path.write_bytes(gzip.compress("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in output).encode(),mtime=0))
            arms[arm]=sha(path)
        if arm!="stock":del chat
        del model,proc
        gc.collect();torch.cuda.empty_cache()
    assert parity["conditioned"]=={**parity["stock"],**parity["table"]}
    write(OUT/"freeze.json",dict(registration=sha(OUT/"registration.json"),probes=parity,answers=arms))
    assert sha(LOCAL/"refs.json")==pin["references"]
    ref=json.loads((LOCAL/"refs.json").read_bytes());hits={}
    for k,v in arms.items():
        p=OUT/(k+".jsonl.gz");assert sha(p)==v
        hits[k]=[grade(r,ref[r["id"]])["hit"] for r in map(json.loads,gzip.decompress(p.read_bytes()).splitlines())]
    write(OUT/"result.json",dict(n=len(ref),correct={k:sum(a) for k,a in hits.items()},paired=paired(hits["conditioned"],hits["stock"]),freeze=sha(OUT/"freeze.json")))
    print("fresh", {k:sum(a) for k,a in hits.items()},flush=True)

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["prepare"]:prep()
    else:
        lock=gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
