"""Check sampled continuations, full laws, window rolls and one-thread latency."""
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from radial.story import generate
from radial.story_cache import Continuation, generate_cached
from radial.story_runtime import load
from research.chat_assets import checksum
from research.story.data import BOUNDARY,key
from research.story.train import write

OUT=Path("evidence/continuation-efficiency")


@torch.inference_mode()
def check(model,prefix,output):
    session=Continuation(model)
    ids=prefix.copy()
    state=session.start(ids)
    error=tv=0.
    top_changes=decisions=rolls=0
    for i in range(len(output)+1):
        original=model.next_logp(torch.tensor([ids[-256:]]))
        error=max(error,float((state-original).abs().max()))
        tv=max(tv,float((state.exp()-original.exp()).abs().sum())/2)
        top_changes+=int(state.argmax()!=original.argmax())
        decisions+=1
        if i<len(output):
            rolls+=int(len(ids)>=256)
            state=session.advance(output[i])
            ids.append(output[i])
    return dict(decisions=decisions,max_abs_logp=error,max_total_variation=tv,top_changes=top_changes,window_rolls=rolls,
        final_cache_bytes=sum(t.numel()*t.element_size() for kv in session.cache for t in kv))


def main():
    torch.set_num_threads(1)
    model,codec=load(Path("docs/model"))
    docs=json.load(open(".local/tenfold/stories.json"))[:16]
    manifest=json.load(open("evidence/tenfold/reservation.json"))
    assert [key(t) for t in docs]==manifest["stories"][:16]
    for fn in (generate,generate_cached):
        fn(model,codec,"A cold day.",23,8,.8)
    rows=[]
    timings=[]
    for i,t in enumerate(docs):
        p=codec.decode(codec.encode(t)[:64])
        times={"full":[],"cache":[]}
        outputs={}
        for rep in range(3):
            for arm in (("full","cache") if (rep+i)%2==0 else ("cache","full")):
                fn=generate if arm=="full" else generate_cached
                start=time.perf_counter()
                out=fn(model,codec,p,23,64,.8)
                times[arm].append(time.perf_counter()-start)
                if arm in outputs: assert out==outputs[arm]
                outputs[arm]=out
        proof=check(model,[BOUNDARY,*codec.encode(p)],outputs["full"]["ids"])
        rows.append(dict(source=key(t),prompt=p,matched=outputs["cache"]==outputs["full"],outputs=outputs,law=proof))
        timings.append(times)
    fixtures=[]
    for prompt,limit in [("",1),("The moon",9),("A small fox ran home. "*52,4),("snow "*270,6)]:
        old=generate(model,codec,prompt,23,limit,.8)
        new=generate_cached(model,codec,prompt,23,limit,.8)
        fixtures.append(dict(prompt=prompt,limit=limit,matched=old==new,stop=old["stop"],law=check(model,[BOUNDARY,*codec.encode(prompt)],old["ids"])))
    durations={arm:np.array([np.median(row[arm]) for row in timings]) for arm in ("full","cache")}
    draws=np.random.default_rng(20261220).integers(16,size=(10000,16))
    ratio=durations["full"][draws].sum(1)/durations["cache"][draws].sum(1)
    ci=np.quantile(ratio,[.025,.975]).tolist()
    full_output=[r["outputs"]["full"] for r in rows]
    result=dict(parameters=sum(p.numel() for p in model.parameters()),prompts=len(rows),
        matched=sum(r["matched"] for r in rows),tokens=sum(len(r["ids"]) for r in full_output),
        stops=dict(Counter(r["stop"] for r in full_output)),speedup=float(durations["full"].sum()/durations["cache"].sum()),
        ci=ci,panel_s={a:float(np.median(np.array([r[a] for r in timings]).sum(0))) for a in durations},
        ms_per_request={a:float(1000*np.median(s)) for a,s in durations.items()},
        max_total_variation=max(r["law"]["max_total_variation"] for r in rows+fixtures),
        max_abs_logp=max(r["law"]["max_abs_logp"] for r in rows+fixtures),
        changed_top1=sum(r["law"]["top_changes"] for r in rows+fixtures),
        max_cache_bytes=max(r["law"]["final_cache_bytes"] for r in rows+fixtures),
        qualified=all(r["matched"] for r in rows+fixtures) and ci[0]>1,
        torch=torch.__version__,machine=platform.machine(),threads=torch.get_num_threads(),
        weights=checksum(Path("docs/model/story.safetensors")),protocol=checksum(Path("research/tenfold/continuation-protocol.md")))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,value in (("result",result),("rows",rows),("times",timings),("fixtures",fixtures)):
        write(OUT/(name+".json"),value)
    print(json.dumps(result),flush=True)


if __name__=="__main__": main()
