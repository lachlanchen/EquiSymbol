"""Replay the released CPU checkpoint against original held-out CPython documents."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from radial.corpus import documents
from radial.runtime import Reader
from radial.train import Positions, evaluate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--write",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    r=Reader()
    rows=documents(args.archive)["test"]
    ids=[np.array([r.boundary,*r.encoder.encode(text).ids,r.boundary]) for _,_,text in rows]
    data=Positions(ids,[r.tables],torch.device("cpu"))
    test=evaluate(r.model,data)
    reference=json.loads(Path("evidence/gpu.json").read_text())["runs"]["radial"]["test"]
    if test["tokens"]!=reference["tokens"] or abs(test["nll"]-reference["nll"])>0.0001:
        raise AssertionError("CPU/GPU test replay differs")
    generator=np.random.default_rng(341)
    hits={k:0 for k in ("radial_top1","radial_top5","prior_top1","prior_top5")}
    prior=np.argsort(-np.asarray(json.loads(Path("model/config.json").read_text())["prior"]))[:5]
    norm=diff=0.
    n=0
    for doc in ids:
        for pos in generator.choice(len(doc)-1,size=min(16,len(doc)-1),replace=False):
            # Use the same previous tokens the fixed-window test likelihood sees.
            start=int(pos)//r.model.context*r.model.context
            history=doc[start:int(pos)+1].tolist()
            y=int(doc[pos+1])
            dist=r.distribution(history)
            norm=max(norm,abs(dist.sum().item()-1))
            top=dist.topk(5).indices.tolist()
            for name,order in (("radial",top),("prior",prior)):
                hits[name+"_top1"]+=int(y==order[0])
                hits[name+"_top5"]+=int(y in order)
            counts=[];totals=[]
            for table,key in zip(r.tables,(history[-1],history[-2]*r.model.n+history[-1] if len(history)>1 else -1)):
                c,t=table.query(key,y)
                counts.append(float(c));totals.append(float(t))
            x=torch.tensor([history])
            targets=torch.full_like(x,y)
            c=torch.tensor(counts).expand(1,len(history),2)
            t=torch.tensor(totals).expand_as(c)
            with torch.inference_mode():
                probability=r.model.logp(x,targets,c,t)[0,-1].exp().item()
            diff=max(diff,abs(dist[y].item()-probability))
            n+=1
    if norm>2e-5 or diff>2e-5:
        raise AssertionError((norm,diff))
    metrics=dict(cpu_test_positions=test["tokens"],cpu_test_nll=test["nll"],cpu_test_ppl=test["perplexity"],
                 suggestion_positions=n,sampling="up to 16 distinct positions per held-out file; seed 341",
                 hit_counts=hits,max_normalization_error=norm,max_target_probability_error=diff,
                 model_sha256=r.release)
    print(json.dumps(metrics,indent=2))
    if args.write: args.write.write_text(json.dumps(metrics,indent=2)+"\n")


if __name__=="__main__":
    main()
