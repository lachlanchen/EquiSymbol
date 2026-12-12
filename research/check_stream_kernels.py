"""Compare full forward and backward passes, including the tied, low-rank dictionary."""
import torch
from torch.nn import functional as F
from pathlib import Path
from research.stream_legend import sha,EVIDENCE,write
from radial.stream_language import StreamLM,LanguageConfig
from research.stream_runtime import job
from research.stream_kernels import linear_nll,objective


def compare(net,ids,targets):
    stats=[]
    gs=[]
    for fast in (False,True):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=objective(net,ids,targets) if fast else net(ids,targets)
        loss.backward()
        gs.append(torch.cat([p.grad.detach().reshape(-1) for p in net.parameters()]))
        stats.append(loss.item())
    a,b=gs
    return dict(elements=a.numel(),standard=stats[0],fast=stats[1],loss_drift=abs(stats[1]-stats[0]),
                relative_gradient=float((b-a).norm()/a.norm()),max_gradient=float((b-a).abs().max()))


def check(run):
    torch.manual_seed(621)
    x=torch.randn((3,127,128),device=run.device,dtype=torch.bfloat16,requires_grad=True)
    k=torch.randn((16384,128),device=run.device,dtype=torch.bfloat16,requires_grad=True)
    y=torch.randint(len(k),(3,127),device=run.device)
    y[:,::3]=-100
    l=linear_nll(x,k,y)
    gx,gk=torch.autograd.grad(l,(x,k))
    ref=F.cross_entropy(F.linear(x,k).flatten(0,1).float(),y.flatten())
    dx,dk=torch.autograd.grad(ref,(x,k))
    plain=dict(loss_error=float(abs(l-ref)),relative_gradient=float(((gx-dx).float().norm()**2+
        (gk-dk).float().norm()**2).sqrt()/((dx.float().norm()**2+dk.float().norm()**2).sqrt())),
        ignored_max=float(gx[:,::3].abs().max()))
    print("linear",plain,flush=True)
    cases=[]
    for depth,repeat in ((3,0),(5,1)):
        net=StreamLM(LanguageConfig(width=192,heads=3,kv=1,depth=depth,hidden=512,
                     repeat=repeat,tail=12288,tail_rank=96)).to(run.device)
        ids=torch.randint(16368,(4,128),device=run.device)
        targets=torch.randint(16368,ids.shape,device=run.device)
        targets[0,:73]=-100
        cases.append(compare(net,ids,targets))
        print("net",cases[-1],flush=True)
    passed=plain["loss_error"]<.001 and plain["relative_gradient"]<.02 and plain["ignored_max"]==0 and all(
        c["loss_drift"]<.001 and c["relative_gradient"]<.02 for c in cases)
    report=dict(bindings={x:sha(x) for x in ("research/stream_kernels.py","research/check_stream_kernels.py",
          "evidence/stream-v1/kernel-plan.md","radial/stream_language.py")},passed=passed,head=plain,
          network=cases,device=run.usage())
    assert passed, report
    write(EVIDENCE/"kernel-check.json",report)


if __name__=="__main__":
    with job(fraction=.34) as owner:
        check(owner)
