"""Train one final visual chat adapter on tree-disjoint conversations, then evaluate."""
import argparse
from collections import Counter
import fcntl
import gc
import gzip
import json
import math
import os
import time

import torch
from torch.nn import functional as F
from radial.vision_batch import Example, backward_group, example, subgroups
from radial.long_vision import LongVisionChat
from research.dialogue_stage_data import LOCAL, OUT, STEPS
from research.long_vision_data import Stream, image
from research.public_qa_data import OUT as FIRST, WORK, sha, write
from research.public_qa_run import CAPS, CONTROLS, TRAINED, generate, load
from research.vision_paths import gpu_lock


def turn_example(chat,row,last_only=False):
    history=row["turns"][-2:-1] if last_only else row["turns"][:-1]
    messages=[dict(role=t["role"],content=[dict(type="text",text=t["content"])]) for t in history]
    if hasattr(chat,"encode"):
        inp=chat.encode(messages)
    else:
        text=chat.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inp=chat.processor(text=[text],return_tensors="pt").to("cuda")
    ids=inp.input_ids[0]
    tok=chat.processor.tokenizer
    target=tok.encode(row["turns"][-1]["content"],add_special_tokens=False)+[tok.eos_token_id]
    if ids.numel()>1536 or len(target)>256:
        raise ValueError(row["id"])
    target=torch.tensor(target,device=ids.device)
    return Example(inp,target,torch.cat([ids,target[:-1]]),ids.numel()-1)


def fit():
    source=json.loads((OUT/"sources.json").read_bytes())
    if sha(LOCAL/"turns.json")!=source["training_rows"] or sha(WORK/"trained.safetensors")!=TRAINED:
        raise ValueError("Unregistered training data or model")
    torch.manual_seed(20261211)
    chat=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",WORK/"trained.safetensors")
    params=list(chat.trainable().values())
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01,fused=True)
    train=json.loads((LOCAL/"turns.json").read_bytes())
    start_cursor=json.loads((WORK/"training-state.json").read_bytes())["cursor"]
    stream=Stream()
    ledger=[]
    started=time.monotonic()
    for s in range(STEPS):
        opt.zero_grad(set_to_none=True)
        batch=[turn_example(chat,r) for r in train[3*s:3*s+3]]
        row,domain=stream.get(start_cursor+s)
        replay=example(chat,row["prompt"],image(row),row["answer"])
        if replay is None or len(batch)!=3:
            raise ValueError("Incomplete training batch")
        batch.append(replay)
        loss=sum(backward_group(chat,g) for g in subgroups(batch))/4
        for p in params:
            if p.grad is not None:
                p.grad.div_(4)
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        opt.step()
        ledger.append(dict(step=s+1,loss=loss,norm=norm,replay=domain,supervised=sum(r.target.numel() for r in batch)))
        if (s+1)%32==0: print("dialogue fit",s+1,round(loss,4),flush=True)
    chat.save(LOCAL/"chat.safetensors")
    write(OUT/"training.json",dict(parent=TRAINED,checkpoint=sha(LOCAL/"chat.safetensors"),ledger=ledger,
         seconds=time.monotonic()-started,peak_bytes=torch.cuda.max_memory_allocated(),trainable=sum(p.numel() for p in params),
         sources=sha(OUT/"sources.json"),protocol=sha(OUT/"protocol.md"),runner=sha(__file__),hardware=torch.cuda.get_device_name()))
    del chat,opt,params
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def evaluate():
    from types import SimpleNamespace
    source=json.loads((OUT/"sources.json").read_bytes())
    training=json.loads((OUT/"training.json").read_bytes())
    if (sha(LOCAL/"chat.safetensors")!=training["checkpoint"] or sha(LOCAL/"validation.json")!=source["validation_rows"]
        or sha(LOCAL/"ifeval.json")!=source["inputs"] or sha(__file__)!=training["runner"]):
        raise ValueError("Modified trained state or inputs")
    main_roster=json.loads((FIRST/"reservation.json").read_bytes())
    assert sha(WORK/"inputs.json")==main_roster["inputs"]
    tasks=json.loads((LOCAL/"ifeval.json").read_bytes())
    previous=json.loads((WORK/"inputs.json").read_bytes())
    validation=json.loads((LOCAL/"validation.json").read_bytes())
    costs,likelihood={},{}
    CAPS["ifeval"]=512
    for arm in ["trained5760","stock","dialogue"]:
        t=time.monotonic()
        if arm=="dialogue":
            reader=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",LOCAL/"chat.safetensors")
            model,proc=reader.model.eval(),reader.processor
        else:
            model,proc=load(arm)
        proc.tokenizer.padding_side="left"
        chat=SimpleNamespace(processor=proc)
        records=tasks+previous if arm=="dialogue" else tasks
        output=[]
        costs[arm]={"restore":time.monotonic()-t,"batches":{}}
        for task in sorted({r["task"] for r in records}):
            group=sorted((r for r in records if r["task"]==task),key=lambda r:len(r["prompt"]))
            bs=4 if task=="xquad_image" else 12
            elapsed=0.
            for i in range(0,len(group),bs):
                answers,sec=generate(model,proc,group[i:i+bs])
                output.extend(answers);elapsed+=sec
            costs[arm]["batches"][task]=elapsed
            print(arm,task,len(group),round(elapsed,1),flush=True)
        byid={r["id"]:r for r in output}
        assert set(byid)=={r["id"] for r in records}
        (OUT/(arm+".jsonl.gz")).write_bytes(gzip.compress("".join(json.dumps(byid[r["id"]],ensure_ascii=False)+"\n" for r in records).encode(),mtime=0))
        likelihood[arm]=[]
        for r in validation:
            a=dict(id=r["id"],lang=r["lang"])
            for last_only in (False,True):
                e=turn_example(chat,r,last_only)
                logits=model(input_ids=e.history[None,:],attention_mask=torch.ones_like(e.history)[None,:],
                   use_cache=False,logits_to_keep=e.target.numel()).logits[0].float()
                a["last_bits" if last_only else "full_bits"]=float(F.cross_entropy(logits,e.target,reduction="sum"))/math.log(2)
                a["tokens"]=e.target.numel()
            likelihood[arm].append(a)
        if arm=="dialogue":del reader
        del model,proc,chat
        gc.collect();torch.cuda.empty_cache()
    write(OUT/"likelihood.json",likelihood)
    write(OUT/"freeze.json",dict(training=sha(OUT/"training.json"),sources=sha(OUT/"sources.json"),costs=costs,
        archives={arm:sha(OUT/(arm+".jsonl.gz")) for arm in likelihood},likelihood=sha(OUT/"likelihood.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["fit","eval"]);action=p.parse_args().action
    lock=gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (fit if action=="fit" else evaluate)()
