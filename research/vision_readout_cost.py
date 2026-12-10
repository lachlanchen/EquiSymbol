"""Paired training-kernel timing and gradient verification on six original training sources."""
import gc
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
import time

import torch
from torch.nn import functional as F

from radial.vision_chat import VisionChat
from research.chat_assets import checksum
from research.train_vision_chat import records,load_image
from research.vision_data import WORK,atom


def kernel(chat,inputs,target,full):
    count=target.shape[-1]
    logits=chat.model(**inputs,use_cache=False,logits_to_keep=0 if full else count).logits[:,-count:].float()
    estimate=chat.model.lm_head.last_ink[0,-count:]
    truth=chat.tiles[target[0]].float()/255
    visible=truth.flatten(1).sum(-1)>0
    pixel=F.binary_cross_entropy_with_logits(estimate[visible],truth[visible],pos_weight=logits.new_tensor(3.)) if visible.any() else estimate.sum()*0
    loss=F.cross_entropy(logits[0],target[0])+.15*pixel
    loss.backward()
    return float(loss.detach())


def run():
    public=Path("evidence/multimodal")
    output=public/"readout-cost.json"
    if output.exists():
        return
    torch.set_num_threads(2)
    train=WORK/"train.jsonl"
    key=checksum(train)
    fit=json.loads((public/"rounds"/key/"result.json").read_text())
    candidate=WORK/"rounds"/key/"candidate.safetensors"
    if checksum(candidate)!=fit["candidate"]:
        raise ValueError("Optical weights changed")
    chat=VisionChat("cuda",candidate)
    selected={}
    for row in records(train):
        domain=row["task"]
        if domain=="translation":
            domain+="-pictured" if row.get("image") else "-typed"
        selected.setdefault(domain,row)
    if len(selected)!=6:
        raise ValueError("Missing input modality")
    traces=[]
    for domain,row in selected.items():
        inputs=chat.inputs(row["prompt"],load_image(row))
        ids=inputs["input_ids"]
        tok=chat.processor.tokenizer
        answer=(tok.encode(row["answer"],add_special_tokens=False)+[tok.eos_token_id])[:384]
        target=torch.tensor([answer],device=chat.device)
        inputs["input_ids"]=torch.cat((ids,target[:,:-1]),dim=1)
        inputs["attention_mask"]=torch.ones_like(inputs["input_ids"])
        reference={}
        timings=defaultdict(list)
        losses=defaultdict(list)
        peaks=defaultdict(list)
        status="complete"
        diff2=norm=prod=othernorm=maxdiff=0.
        for repetition in range(4):
            for full in ((False,True) if repetition%2==0 else (True,False)):
                mode="full" if full else "answer"
                chat.model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                try:
                    value=kernel(chat,inputs,target,full)
                    torch.cuda.synchronize()
                except torch.cuda.OutOfMemoryError:
                    status=mode+"_out_of_memory"
                    chat.model.zero_grad(set_to_none=True)
                    gc.collect();torch.cuda.empty_cache()
                    break
                wall=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated()
                losses[mode].append(value)
                if repetition:
                    timings[mode].append(wall)
                    peaks[mode].append(peak)
                if repetition==0:
                    for name,param in chat.trainable().items():
                        grad=param.grad.detach().cpu().double().flatten()
                        if not full:
                            reference[name]=grad
                        else:
                            old=reference[name]
                            diff=grad-old
                            maxdiff=max(maxdiff,float(diff.abs().max()))
                            diff2+=float(diff@diff);norm+=float(grad@grad)
                            othernorm+=float(old@old);prod+=float(old@grad)
            if status!="complete":
                break
        record=dict(group=row["group"],task=domain,prompt_tokens=ids.shape[1],target_tokens=len(answer),
                    full_projected=inputs["input_ids"].shape[1],answer_projected=len(answer),status=status,
                    seconds=dict(timings),peak_allocated=dict(peaks),loss=dict(losses))
        if status=="complete":
            record.update(relative_l2_gradient=math.sqrt(diff2/norm),cosine_gradient=prod/math.sqrt(norm*othernorm),
                          max_gradient_difference=maxdiff,full_over_answer=median(timings["full"])/median(timings["answer"]))
        traces.append(record)
    atom(output,dict(train=key,weights=fit["candidate"],code=checksum(Path(__file__)),rows=traces,
                     device=torch.cuda.get_device_name(),warm_paired_repeats=3))


if __name__=="__main__":
    import fcntl
    from research.vision_owner import PROJECT_LOCK
    with PROJECT_LOCK.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run()
