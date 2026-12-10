"""Validation selection and locked single-device comparisons."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from safetensors.torch import save_file,load_file
from tokenizers import Tokenizer

from radial.corpus import documents,fit_tokenizer
from radial.lexical import LexicalRadial,partition
from radial.model import Model,SparseCounts
from radial.train import BATCH,LENGTH,WIDTH,LAYERS,Positions,evaluate
from research.implementation import Control
from research.sweep import wikipedia,write

OUT=Path("evidence/parity")
LOCAL=Path(".local/parity")
DOMAINS={"python":2048,"wiki":2048,"wiki8192":8192,"wiki32768":32768}
CONFIGS=["lex128x16","lex256x16","lex512x16","lex128x32","lex256x32","lex512x32"]
CONTROLS=["radial","flat","standard","adaptive"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepared(domain):
    raw=documents(Path(".local/Python-3.12.8.tar.xz")) if domain=="python" else wikipedia(Path(".local/wiki"))
    enc=Tokenizer.from_file("model/tokenizer.json") if domain=="python" else fit_tokenizer(raw["train"],vocab_size=DOMAINS[domain])
    n=enc.get_vocab_size()+1
    def ids(rows):
        return [np.asarray([n-1,*enc.encode(text).ids,n-1],dtype=np.int64) for _,_,text in rows]
    train=ids(raw["train"])
    def tables(docs):
        return [SparseCounts.fit(docs,n,i) for i in (1,2)]
    full=tables(train)
    prior=np.bincount(np.concatenate(train),minlength=n)+1
    dev=Positions(ids(raw["valid"]),[full],"cuda:0")
    fit=Positions(train,[tables(train[1::2]),tables(train[::2])],"cuda:0")
    return fit,dev,enc,prior,full,raw


def model_for(name, prior):
    n=len(prior)
    if name.startswith("lex"):
        common,rank=map(int,name[3:].split("x"))
        return LexicalRadial(n,partition(prior,common),prior,WIDTH,LENGTH,LAYERS,rank)
    cls=Control if name=="adaptive" else Model
    return cls(n,partition(prior,32),np.empty((n,0),np.float32),prior,WIDTH,LENGTH,LAYERS,name,True)


def train(name, seed, data, path, screen):
    fit,dev,_,prior,_,_=data
    torch.manual_seed(seed)
    model=model_for(name,prior).cuda()
    rng=torch.Generator(device="cuda:0").manual_seed(seed+1)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    warm=fit.get(fit.starts[:BATCH])
    (-model.logp(*warm).mean()).backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    results={}
    step=0
    seconds=0.
    while "updates" not in results or (not screen and "time" not in results):
        model.train()
        begin=time.perf_counter()
        for _ in range(25):
            step+=1
            idx=torch.randint(len(fit.starts),(BATCH,),generator=rng,device="cuda")
            for group in opt.param_groups:
                group["lr"]=.002*min(step/40,1.)
            opt.zero_grad(set_to_none=True)
            loss=-model.logp(*fit.get(fit.starts[idx])).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        torch.cuda.synchronize()
        seconds+=time.perf_counter()-begin
        labels=[]
        if step==1000:labels.append("updates")
        if not screen and seconds>=12 and "time" not in results:labels.append("time")
        if not labels:continue
        peak=torch.cuda.max_memory_allocated()
        score=evaluate(model,dev)
        for label in labels:
            ck=LOCAL/(path.stem+"-"+label+".safetensors")
            result=dict(step=step,seconds=seconds,peak_bytes=peak,validation_nll=score["nll"],validation_tokens=score["tokens"])
            if not screen:
                save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(ck))
                result["weights"]=sha(ck)
            results[label]=result
    output=dict(name=name,seed=seed,parameters=sum(p.numel() for p in model.parameters()),endpoints=results)
    write(path,output)
    print(path.stem,[(k,round(v["validation_nll"],5),v["step"]) for k,v in results.items()],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["screen","final","score"])
    ap.add_argument("--domains",nargs="+",default=list(DOMAINS))
    args=ap.parse_args()
    if torch.cuda.device_count()!=1:raise RuntimeError("Expose exactly one GPU")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    for domain in args.domains:
        data=prepared(domain)
        if args.stage=="screen":
            # The published validation controls are available from the earlier study;
            # rerun all four here on the development seed for a contemporary check.
            choices=CONFIGS+CONTROLS
            if domain.startswith("wiki"):
                # Evaluate both domain extremes first. Middle vocabulary uses the same screen.
                choices=list(choices)
            for name in choices:
                path=OUT/f"dev-{domain}-{name}.json"
                if not path.exists():train(name,707,data,path,True)
        elif args.stage=="final":
            choices=json.loads((OUT/"selection.json").read_text())["choices"]
            for seed in (101,202,303):
                names=[choices[domain],*CONTROLS]
                random.Random(seed).shuffle(names)
                for name in names:
                    path=OUT/f"fit-{domain}-{seed}-{name}.json"
                    if not path.exists():train(name,seed,data,path,False)
        else:
            from research.parity_score import score_domain
            score_domain(domain,data)
        del data
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
