"""Registered single-device comparison. Run from the repository root."""
import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from radial.corpus import documents, fit_tokenizer
from radial.model import Model, SparseCounts
from radial.train import BATCH, LAYERS, LENGTH, WIDTH, Positions, evaluate

ARMS = ("radial","flat","rank","adaptive","shuffled","radial_nomem","flat_nomem")
WIKI_PINS = {"train":"e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
             "validation":"204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
             "test":"5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"}
OUTPUT = Path("evidence/sweep")


def write(path,data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    temp.replace(path)


def wikipedia(folder):
    result = {}
    for split, digest in WIKI_PINS.items():
        path = folder/f"{split}-00000-of-00001.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"WikiText checksum mismatch in {split}")
        articles = []
        lines = []
        def finish():
            text = "".join(lines)
            if text.strip():
                articles.append((text.strip().splitlines()[0],hashlib.sha256(text.encode()).hexdigest(),text))
        records = pq.read_table(path,columns=["text"])["text"].to_pylist()
        for i, line in enumerate(records):
            title = re.fullmatch(r" = [^=].*? = \n",line)
            if title and 0<i<len(records)-1 and not records[i-1].strip() and not records[i+1].strip():
                finish()
                lines = []
            lines.append(line)
        finish()
        assert len(articles) == (600 if split=="train" else 60)
        result["valid" if split=="validation" else split]=articles
    return result


def prepare(domain, raw, enc=None, output=OUTPUT):
    if enc is None:
        enc = Tokenizer.from_file("model/tokenizer.json") if domain=="python" else fit_tokenizer(raw["train"])
    boundary = enc.get_vocab_size()
    n = boundary+1
    sequences, manifest = {},{}
    seen=set()
    for split, rows in raw.items():
        sequences[split],manifest[split]=[],[]
        for name, digest, text in rows:
            if digest in seen:
                raise ValueError(f"Duplicate text in {domain}: {name}")
            seen.add(digest)
            ids=enc.encode(text).ids
            assert enc.decode(ids)==text
            sequences[split].append(np.asarray([boundary,*ids,boundary],np.int64))
            manifest[split].append([name,digest,len(text.encode()),len(ids)+1])
    train=sequences["train"]
    def memory(rows):
        return [SparseCounts.fit(rows,n,order) for order in (1,2)]
    full=memory(train)
    folds=[memory(train[1::2]),memory(train[::2])]
    data={s:Positions(rows,folds if s=="train" else [full],"cuda:0") for s,rows in sequences.items()}
    prior=np.bincount(np.concatenate(train),minlength=n)+1
    ranked=np.argsort(-prior,kind="stable").tolist()
    groups=[[v] for v in ranked[:32]]+[ranked[i:i+32] for i in range(32,n,32)]
    tail=ranked[32:]
    random.Random(114).shuffle(tail)
    shuffled=groups[:32]+[tail[i:i+32] for i in range(0,len(tail),32)]
    write(output/f"{domain}-corpus.json",dict(splits=manifest,tokenizer_sha256=hashlib.sha256(enc.to_str().encode()).hexdigest(),
                                               memory_resident_array_bytes=sum(t.nbytes for t in full)))
    return data,prior,groups,shuffled


def fit(domain,arm,seed,prepared,model_type=Model):
    data,prior,groups,shuffled=prepared
    mode="radial" if arm=="shuffled" else arm.split("_")[0]
    use_memory=not arm.endswith("_nomem")
    torch.manual_seed(seed)
    model=model_type(len(prior),shuffled if arm=="shuffled" else groups,np.empty((len(prior),0),np.float32),
                prior,WIDTH,LENGTH,LAYERS,mode,use_memory).cuda()
    rng=torch.Generator(device="cuda:0").manual_seed(seed+1)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    # Preallocate CUDA library kernels without altering the initial parameters or window RNG.
    warm=data["train"].get(data["train"].starts[:BATCH])
    (-model.logp(*warm).mean()).backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    record=dict(domain=domain,arm=arm,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                gpu=torch.cuda.get_device_name(0),torch=torch.__version__,endpoints={})
    step=0
    elapsed=0.
    while len(record["endpoints"])<2:
        model.train()
        start=time.perf_counter()
        for _ in range(25):
            step+=1
            index=torch.randint(len(data["train"].starts),(BATCH,),generator=rng,device="cuda")
            batch=data["train"].get(data["train"].starts[index])
            for g in opt.param_groups:g["lr"]=.002*min(step/40,1)
            opt.zero_grad(set_to_none=True)
            loss=-model.logp(*batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        torch.cuda.synchronize()
        elapsed+=time.perf_counter()-start
        which=[]
        if step==1000:which.append("updates")
        if elapsed>=12 and "time" not in record["endpoints"]:which.append("time")
        if which:
            peak=torch.cuda.max_memory_allocated()
            entry=dict(step=step,seconds=elapsed,peak_bytes=peak,validation=evaluate(model,data["valid"]),test=evaluate(model,data["test"]))
            for key in which:record["endpoints"][key]=entry
    return record


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("wikidir",type=Path)
    args=p.parse_args()
    if torch.cuda.device_count()!=1:raise RuntimeError("Expose one GPU")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    OUTPUT.mkdir(exist_ok=True)
    for domain in ("wiki","python"):
        raw=wikipedia(args.wikidir) if domain=="wiki" else documents(args.archive)
        prepared=prepare(domain,raw)
        for seed in (101,202,303):
            arms=list(ARMS)
            random.Random(seed).shuffle(arms)
            for arm in arms:
                path=OUTPUT/f"{domain}-{seed}-{arm}.json"
                if path.exists():continue
                result=fit(domain,arm,seed,prepared)
                write(path,result)
                print(domain,seed,arm,round(result["endpoints"]["time"]["test"]["perplexity"],3),flush=True)
        del prepared
        torch.cuda.empty_cache()


if __name__=="__main__":main()
