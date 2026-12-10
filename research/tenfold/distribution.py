"""Compare full normalized next-token laws, after all tenfold checkpoints are frozen."""
import json
import math
import statistics

import torch

from radial.story_runtime import load
from research.chat_assets import checksum
from research.story.data import BOUNDARY
from research.story.train import write
from research.tenfold.data import OUT, WORK
from pathlib import Path


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    result=json.loads((OUT/"result.json").read_text())
    sel=json.loads((OUT/"selection.json").read_text())
    assert result["selection"]==checksum(OUT/"selection.json")
    ref,codec=load(Path("docs/model"))
    model,_=load(WORK/sel["selected"])
    assert checksum(WORK/sel["selected"]/"story.safetensors")==sel["checkpoints"][sel["selected"]]
    layout=json.loads((Path("docs/model")/"codec.json").read_text())["layout"]
    rows=[]
    for i,t in enumerate(json.loads((WORK/"stories.json").read_text())[:32]):
        ids=codec.encode(t)
        for label,j in (("first",0),("middle",len(ids)//2),("final",len(ids)-1)):
            x=torch.tensor([[BOUNDARY,*ids[:j]][-256:]])
            lp,lq=[m.next_logp(x)[0].double() for m in (ref,model)]
            # Normalize the archived float32 log scores again in binary64.
            lp-=lp.logsumexp(0);lq-=lq.logsumexp(0)
            p,q=lp.exp(),lq.exp()
            a,b=p[layout],q[layout]
            at,bt=a[1024:].view(-1,32),b[1024:].view(-1,32)
            ag,bg=at.sum(1),bt.sum(1)
            ar,br=torch.cat((a[:1024],ag)),torch.cat((b[:1024],bg))
            root_kl=float((ar*(ar/br).log2()).sum())
            local_kl=float((at*((at/ag[:,None])/(bt/bg[:,None])).log2()).sum())
            kl=float((p*(lp-lq)).sum())/math.log(2)
            assert abs(root_kl+local_kl-kl)<1e-10
            diff=lq-lp
            top=lp.topk(2)
            gap=float(top.values[0]-top.values[1])
            span=float(diff.max()-diff.min())
            same=int(lp.argmax())==int(lq.argmax())
            assert not gap>span or same
            rows.append(dict(source_index=i,position=label,target_index=j,target_id=ids[j],
                       teacher_top=int(lp.argmax()),student_top=int(lq.argmax()),top_agrees=same,
                       teacher_target_p=float(p[ids[j]]),student_target_p=float(q[ids[j]]),
                       kl_bits=kl,root_kl_bits=root_kl,conditional_kl_bits=local_kl,
                       total_variation=float((p-q).abs().sum()/2),teacher_gap_nats=gap,
                       tilt_span_nats=span,certified=gap>span))
    means={}
    for name,group in [("first",[r for r in rows if r["position"]=="first"]),
                       ("conditioned",[r for r in rows if r["position"]!="first"])]:
        means[name]=dict(n=len(group),certified=sum(r["certified"] for r in group),
                          top_matches=sum(r["top_agrees"] for r in group),
                          **{k:statistics.mean(r[k] for r in group) for k in ("kl_bits","root_kl_bits","conditional_kl_bits","total_variation")})
    write(OUT/"distributions.json",dict(selection=result["selected"],protocol=checksum(Path("research/tenfold/distribution-protocol.md")),
          result=checksum(OUT/"result.json"),means=means,rows=rows))


if __name__=="__main__":
    main()
