"""Streaming held-document transfer test with bounded causal cache and expert routing."""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np
import torch

from radial.runtime import Reader
from research.sweep import wikipedia, write


def go_docs(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!="ad345ac421e90814293a9699cca19dd5238251c3f687980bbcae28495b263531":
        raise ValueError("Go source checksum mismatch")
    docs=[]
    with tarfile.open(path) as z:
        for m in z:
            name=m.name
            parts=Path(name).parts
            if not m.isfile() or parts[:2]!=("go","src") or not name.endswith(".go") or name.endswith("_test.go"):
                continue
            if {"cmd","vendor","testdata"} & set(parts) or m.size<1024:continue
            raw=z.extractfile(m).read()
            try:text=raw.decode()
            except UnicodeDecodeError:continue
            docs.append((name,hashlib.sha256(raw).hexdigest(),text))
    return sorted(docs,key=lambda d:hashlib.sha256(("radial-transfer-341/"+d[0]).encode()).digest())[:64]


def base_prob(r,ids):
    n=r.model.n
    seq=np.asarray(ids,np.int64)
    x,y=seq[:-1],seq[1:]
    length=r.model.context
    pad=(-len(x))%length
    x=np.pad(x,(0,pad),constant_values=r.boundary).reshape(-1,length)
    y=np.pad(y,(0,pad),constant_values=r.boundary).reshape(-1,length)
    second=np.full_like(x,-1)
    second[:,1:]=x[:,:-1]*n+x[:,1:]
    counts,totals=zip(*(table.query(ctx,y) for table,ctx in zip(r.tables,(x,second))))
    args=[torch.from_numpy(a) for a in (x,y,np.stack(counts,-1),np.stack(totals,-1))]
    with torch.inference_mode():
        return torch.cat([r.model.logp(*(a[i:i+16] for a in args)).double().exp().ravel() for i in range(0,len(x),16)]).numpy()[:len(seq)-1]


def score_sequence(ids,base):
    weights=np.full(3,1/3)
    counts,totals=Counter(),Counter()
    recent=deque()
    bits=np.zeros(5,dtype=np.float64)
    for i,(y,q) in enumerate(zip(ids[1:],base)):
        contexts=[(ids[i],)]
        if i:contexts.append((ids[i-1],ids[i]))
        experts=[q]
        for ctx in contexts:
            experts.append((counts[ctx,y]+16*q)/(totals[ctx]+16))
        if i==0:experts.append(q)
        experts=np.asarray(experts)
        adaptive=weights@experts
        bits-=np.log2([*experts,experts.mean(),adaptive])
        posterior=weights*experts/adaptive
        weights=(255/256)*posterior+1/(3*256)
        # A transition enters the cache after its target has been scored.
        for ctx in contexts:
            counts[ctx,y]+=1
            totals[ctx]+=1
        recent.append((contexts,y))
        if len(recent)>2048:
            expired,symbol=recent.popleft()
            for ctx in expired:
                counts[ctx,symbol]-=1
                totals[ctx]-=1
                if not counts[ctx,symbol]:del counts[ctx,symbol]
                if not totals[ctx]:del totals[ctx]
    protected=1-float(np.logaddexp2(-bits[0],-bits[4]))
    if protected>min(bits[0],bits[4])+1.00000001:raise AssertionError("sequence mixture bound")
    return dict(zip(("base","cache1","cache2","uniform","adaptive","protected"),[*bits,protected]))


def summarize(rows):
    names=list(rows[0]["bits"])
    costs=np.array([[r["bits"][n] for n in names] for r in rows])
    sizes=np.array([r["bytes"] for r in rows])
    draws=np.random.default_rng(341).integers(len(rows),size=(10000,len(rows)))
    totals=costs.sum(0)/sizes.sum()
    diag={}
    for a,b in (("protected","base"),("adaptive","uniform"),("uniform","base")):
        diff=costs[:,names.index(a)]-costs[:,names.index(b)]
        dist=diff[draws].sum(1)/sizes[draws].sum(1)
        diag[a+"-"+b]={"delta_bits_per_byte":float(diff.sum()/sizes.sum()),"ci95":np.quantile(dist,[.025,.975]).tolist()}
    return dict(bpb=dict(zip(names,totals)),paired=diag,bytes=int(sizes.sum()),documents=len(rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("go_archive",type=Path)
    parser.add_argument("wikidir",type=Path)
    args=parser.parse_args()
    r=Reader()
    torch.set_num_threads(1)
    report={}
    for domain,rows in (("go",go_docs(args.go_archive)),("wiki",wikipedia(args.wikidir)["test"])):
        records=[]
        for name,sha,text in rows:
            text=text.encode()[:8192].decode(errors="ignore")
            tokens=[r.boundary,*r.encoder.encode(text).ids,r.boundary]
            scores=score_sequence(tokens,base_prob(r,tokens))
            records.append(dict(name=name,sha256=sha,bytes=len(text.encode()),positions=len(tokens)-1,bits=scores))
        report[domain]=dict(summary=summarize(records),rows=records)
    write(Path("evidence/transfer.json"),report)
    print(json.dumps({k:v["summary"] for k,v in report.items()},indent=2))


if __name__=="__main__":main()
