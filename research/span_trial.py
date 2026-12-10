"""Paired training and evaluation of conditional and global passage models."""
import argparse
import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from radial.reading import Reader
from radial.span import WIDTH, RELEASE, SpanHead, feature_batch,batch_features,extract
from research.chat_assets import checksum,WEIGHTS,CHECKPOINT
from research.reading_data import grade,roster
from research.span_data import select,TYDI
from research.sweep import write

OUT=Path("evidence/span")
MODES=("radial","global","independent")


def elapsed():
    torch.cuda.synchronize()
    return time.perf_counter()


def features(net,rows):
    out=[]
    for i in range(0,len(rows),8):
        out.extend(feature_batch(net,rows[i:i+8]))
    return out


def fit(net):
    rows=select(net.tokenizer,"train")
    start=elapsed()
    vectors=features(net,rows)
    stats=dict(shared_feature_seconds=elapsed()-start,base_sha=WEIGHTS,rows=len(rows),ids=[r["id"] for r in rows],files={},arms={})
    gold=torch.tensor([r["gold"] for r in rows],device=net.device)
    RELEASE.mkdir(parents=True,exist_ok=True)
    for mode in MODES:
        torch.manual_seed(1907)
        head=SpanHead(net.width,mode).to(net.device)
        opt=torch.optim.AdamW(head.parameters(),lr=.001)
        rng=torch.Generator().manual_seed(1907)
        losses=[]
        start=elapsed()
        for epoch in range(6):
            acc=0.
            for idx in torch.randperm(len(rows),generator=rng).split(32):
                states=batch_features(vectors,idx.tolist())
                out,a,b=head(*states)
                i,j=gold[idx].unbind(-1)
                if mode=="independent":
                    loss=F.cross_entropy(a,i)+F.cross_entropy(b,j)
                else:
                    loss=-out[torch.arange(len(i),device=net.device),i,j-i].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                acc+=loss.detach().item()*len(idx)
            losses.append(acc/len(rows))
        stats["arms"][mode]=dict(seconds=elapsed()-start,nll=losses,parameters=sum(p.numel() for p in head.parameters()))
        ckpt=RELEASE/(mode+".safetensors")
        save_file({k:t.detach().cpu() for k,t in head.state_dict().items()},str(ckpt))
        stats["files"][ckpt.name]=checksum(ckpt)
        print(mode,stats["arms"][mode],flush=True)
    stats["peak_gpu_bytes"]=torch.cuda.max_memory_allocated()
    write(RELEASE/"fit.json",stats)


def metrics(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r["title"]].append(i)
    g=list(groups.values())
    rng=np.random.default_rng(1907)
    picks=rng.integers(0,len(g),(10000,len(g)))
    out={}
    for mode in (*MODES,"mixture"):
        arr=np.array([r[mode]["grade"] for r in rows])
        central=arr.mean(0)
        item=dict(exact_count=int(arr[:,0].sum()),f1=float(central[1]),vs={})
        for ctrl in MODES:
            delta=arr-np.array([r[ctrl]["grade"] for r in rows])
            sums=np.array([delta[ids].sum(0) for ids in g])
            counts=np.array([len(ids) for ids in g])
            boot=sums[picks].sum(1)/counts[picks].sum(1)[:,None]
            item["vs"][ctrl]=np.quantile(boot,[.025,.975],axis=0).T.tolist()
        out[mode]=item
    return dict(rows=len(rows),articles=len(g),arms=out)


@torch.no_grad()
def evaluate(net):
    OUT.mkdir(parents=True,exist_ok=True)
    fit_path=RELEASE/"fit.json"
    info=json.loads(fit_path.read_text())
    train=select(net.tokenizer,"train")
    assert [r["id"] for r in train]==info["ids"]
    old=roster(net.tokenizer,"dev")
    dev=select(net.tokenizer,"dev",excluded=train+old)
    other=select(net.tokenizer,"tydi",excluded=train+old+dev,excluded_titles={r["title"] for r in train})
    heads={}
    for mode in MODES:
        path=RELEASE/(mode+".safetensors")
        if checksum(path)!=info["files"][path.name]:raise ValueError(path)
        head=SpanHead(net.width,mode).to(net.device).eval()
        head.load_state_dict(load_file(str(path)))
        heads[mode]=head
    for name,rows in (("squad",dev),("tydi",other)):
        rows_out=[]
        for i in range(0,len(rows),8):
            batch=rows[i:i+8]
            vs=feature_batch(net,batch)
            x=batch_features(vs,range(len(vs)))
            laws={mode:head(*x)[0] for mode,head in heads.items()}
            laws["mixture"]=torch.logaddexp(laws["radial"],laws["global"])-np.log(2.)
            choices={m:law.flatten(1).argmax(1).tolist() for m,law in laws.items()}
            for j,row in enumerate(batch):
                record={k:row[k] for k in ("id","title")}
                for mode,ids in choices.items():
                    text=extract(row["passage"],vs[j][2],ids[j])
                    record[mode]=dict(text=text,start=ids[j]//WIDTH,length=ids[j]%WIDTH+1,grade=grade(text,row["answers"]))
                rows_out.append(record)
        summary=metrics(rows_out)
        write(OUT/(name+".json"),dict(fit=checksum(fit_path),rows=rows_out,summary=summary))
        print(name,summary["rows"],{m:(v["exact_count"],v["f1"]) for m,v in summary["arms"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","eval"))
    args=p.parse_args()
    if torch.cuda.device_count()!=1 or checksum(CHECKPOINT/"model.safetensors")!=WEIGHTS:raise ValueError("Training device or backbone differs")
    torch.set_num_threads(2)
    net=Reader(device="cuda")
    (fit if args.stage=="fit" else evaluate)(net)
