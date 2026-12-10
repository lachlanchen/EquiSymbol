"""Group the matched dense probabilities and locate the shared-text loss gap."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from radial.story_common import COMMON
from radial.story_runtime import load
from research.chat_assets import checksum
from research.extended.data import ROOT, OUT
from research.story.data import BOUNDARY
from research.story.train import write


def per_token(model, inputs, targets, layout, compact):
    hidden=model.hidden(inputs)
    addr=model.address[targets]
    root=(addr-COMMON).clamp_min(0)//32+COMMON
    exit_id=torch.where(addr<COMMON,addr,root)
    if compact:
        head=model.root_scores(hidden).double().log_softmax(-1)
        q=hidden@model.proj.weight
        tail=(model.code[(root-COMMON)] @ q.unsqueeze(-1)).squeeze(-1)+F.linear(q,model.slot)+model.local_bias[root-COMMON]
        local=tail.double().log_softmax(-1).gather(-1,((addr-COMMON).clamp_min(0)%32).unsqueeze(-1)).squeeze(-1)
    else:
        ordered=F.linear(hidden,model.embedding.weight).double()[:,:,layout]
        buckets=ordered[:,:,COMMON:].unflatten(-1,(-1,32))
        group=torch.logsumexp(buckets,dim=-1)
        head=torch.cat((ordered[:,:,:COMMON],group),dim=-1).log_softmax(-1)
        leaf=ordered.gather(-1,addr.unsqueeze(-1)).squeeze(-1)
        local=leaf-group.gather(-1,(root-COMMON).unsqueeze(-1)).squeeze(-1)
    selection=head.gather(-1,exit_id.unsqueeze(-1)).squeeze(-1)
    local=torch.where(addr<COMMON,0.,local)
    return -selection/math.log(2),-local/math.log(2),addr<COMMON


@torch.inference_mode()
def run():
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",choices=["cuda","cpu"],default="cpu")
    device=cli.parse_args().device
    torch.set_num_threads(1)
    cfg=json.loads((ROOT/"codec.json").read_text())
    layout=torch.tensor(cfg["layout"],device=device)
    test=json.loads((OUT/"test.json").read_text())
    texts=[r["text"] for r in json.loads((ROOT/"test.json").read_text())]
    from hashlib import sha256
    assert [sha256(t.encode()).hexdigest() for t in texts]==test["ids"][:len(texts)]
    parts={}
    for arm in ("radial","flat"):
        model,codec=load(ROOT/("final-"+arm))
        model=model.to(device)
        records=[]
        for i,text in enumerate(texts):
            ids=codec.encode(text)
            whole=[BOUNDARY,*ids]
            sums=np.zeros(3)
            n=0
            for j in range(0,len(ids),128):
                left=max(0,j-128); right=min(j+128,len(ids))
                batch=torch.tensor([whole[left:right+1]],device=device)
                root,local,common=per_token(model,batch[:,:-1],batch[:,1:],layout,arm=="radial")
                ix=slice(j-left,None)
                h=root[0,ix]; t=local[0,ix]; c=common[0,ix]
                sums += [float(h[c].sum()),float(h[~c].sum()),float(t.sum())]
                n+=int(c.sum())
            records.append(dict(direct=sums[0],group=sums[1],conditional=sums[2],common=n,
                      tokens=len(ids),delta_from_saved=float(sums.sum()-test["arms"][arm][i]["bits"])))
        parts[arm]=records
    # Relabel token IDs while transporting their addresses, leaving trained weights fixed.
    m,codec=load(ROOT/"final-radial")
    rng=np.random.default_rng(20261211)
    permutation=torch.tensor(rng.permutation(8192))
    address=m.address.clone()
    max_error=0.
    for item in texts[:16]:
        orig=torch.tensor([[BOUNDARY,*codec.encode(item)[:64]]])
        m.address.copy_(address)
        original=m.next_logp(orig)
        m.address[permutation]=address
        relabeled=m.next_logp(permutation[orig])[:,permutation]
        max_error=max(max_error,float((relabeled-original).abs().max()))
    bytes_=sum(test["bytes"][:len(texts)])
    report={"test_sha256":checksum(OUT/"test.json"),"bytes":bytes_,"rows":parts,"permutation_seed":20261211,
            "permutation_rows":16,"max_relabel_logp_error":max_error,"arm":{}}
    for arm,rs in parts.items():
        report["arm"][arm]=dict(by_bits_per_byte={k:sum(r[k] for r in rs)/bytes_ for k in ("direct","group","conditional")},
             common_tokens=sum(r["common"] for r in rs),tokens=sum(r["tokens"] for r in rs),
             max_document_drift_bits=max(abs(r["delta_from_saved"]) for r in rs))
    assert max_error==0 and max(v["max_document_drift_bits"] for v in report["arm"].values())<.04
    write(OUT/"factors.json",report)


if __name__=="__main__":
    run()
