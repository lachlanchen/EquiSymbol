"""Independent held summary, CPU document checks, and training-span witnesses."""
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from radial.story_runtime import load
from research.chat_assets import checksum
from research.extended.overlap import fixtures,scan
from research.story.data import BOUNDARY,key
from research.story.train import write
from research.tenfold.data import OUT,WORK
from research.tenfold.train import ROOT


def interval_check(values,baseline,weights,seed,record):
    weights=np.asarray(weights)
    diff=np.asarray(values,dtype=float)-np.asarray(baseline,dtype=float)
    rng=np.random.Generator(np.random.PCG64(seed))
    replicates=[]
    for _ in range(50):
        batch=rng.choice(len(weights),size=(200,len(weights)),replace=True)
        replicates.extend(np.sum(diff[batch],axis=1)/np.sum(weights[batch],axis=1))
    ci=np.percentile(replicates,[2.5,97.5])
    error=max(abs(diff.sum()/weights.sum()-record["delta"]),max(abs(ci-record["ci"])))
    if error>1e-11:raise ValueError(f"Paired interval drift {error}")
    return float(error)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    results=json.loads((OUT/"result.json").read_text())
    all_rows=json.loads((OUT/"measurements.json").read_text())
    assert results["measurements"]==checksum(OUT/"measurements.json")
    n=results["n_stories"]
    docs=json.loads((WORK/"stories.json").read_text())
    ids=json.loads((OUT/"reservation.json").read_text())["stories"]
    assert ids==[key(t) for t in docs] and n==len(docs)
    names=["reference",results["selected"]]
    cpu={}
    for name in names:
        model,codec=load(Path("docs/model") if name=="reference" else WORK/name)
        drift=[]
        for i in (0,31,127,255,384,511):
            tokens=[BOUNDARY,*codec.encode(docs[i])]
            bits=0.
            for j in range(0,len(tokens)-1,128):
                start=max(j-128,0)
                x=torch.tensor([tokens[start:j+129]])
                losses=model.losses(x[:,:-1],x[:,1:])[0,j-start:]
                bits+=float(losses.double().sum())/math.log(2)
            other=all_rows["arms"][name]["documents"][i]["bits"]
            drift.append(abs(other-bits))
        cpu[name]=dict(max_bits_per_document=max(drift),indices=[0,31,127,255,384,511])
        assert max(drift)<.03
    corpus=ROOT/"train.u16"
    meta=json.loads(Path("evidence/extended/corpus.json").read_text())
    assert checksum(corpus)==meta["train_sha256"]
    stream=np.memmap(corpus,dtype="<u2",mode="r")
    queries=[codec.encode(t) for t in docs]
    for k in names:
        queries.extend([codec.encode(row["text"]) for row in all_rows["arms"][k]["samples"]])
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);exe=work/"overlap"
        subprocess.run(["c++","-std=c++17","-O3","research/extended/overlap.cpp","-o",str(exe)],check=True)
        num=fixtures(exe,work)
        hits=scan(exe,queries,corpus,work)
    spans=[]
    for q,(size,end,witness,c16,c32) in zip(queries,hits,strict=True):
        if size:
            assert list(stream[witness+1-size:witness+1])==q[end+1-size:end+1]
        spans.append(dict(length=len(q),longest=size,query_end=end,training_end=witness,covered16=c16,covered32=c32))
    levels={}
    for label,index in [("all",list(range(n))),("less_than_half",[i for i,h in enumerate(spans[:n]) if h["longest"]*2<h["length"]])]:
        denominator=sum(all_rows["bytes"][i] for i in index)
        levels[label]=dict(n=len(index),bpb={k:sum(all_rows["arms"][k]["documents"][i]["bits"] for i in index)/denominator for k in names})
    # A second reduction uses pair correctness from actual strings, not the stored grade flags.
    errors=[]
    for name,row in all_rows["arms"].items():
        count=sum(all(b["first_word"].casefold()==q["answers"][i].casefold() for i,b in enumerate(q["rows"])) for q in row["facts"])
        assert count==results["models"][name]["facts"]["all"]["greedy"]["both"]
        refrow=all_rows["arms"]["reference"]
        def fact_values(x):
            return [all(b["first_word"].casefold()==q["answers"][i].casefold() for i,b in enumerate(q["rows"])) for q in x["facts"]]
        errors.append(interval_check(fact_values(row),fact_values(refrow),[1]*len(row["facts"]),20261212,results["models"][name]["free_pairs"]))
        for split,sl in [("stories",slice(0,n)),("wiki",slice(n,None))]:
            value=sum(e["bits"] for e in row["documents"][sl])/sum(all_rows["bytes"][sl])
            assert abs(value-results["models"][name][split]["bits_per_byte"])<1e-12
            errors.append(interval_check([r["bits"] for r in row["documents"][sl]],[r["bits"] for r in refrow["documents"][sl]],all_rows["bytes"][sl],20261212,results["models"][name][split]))
    dialogue_out=Path("evidence/tenfold-dialogue")
    dlg=json.loads((dialogue_out/"measurements.json").read_text())
    ds=json.loads((dialogue_out/"result.json").read_text())["models"]
    for name,row in dlg.items():
        for lang,docs_ in row["documents"].items():
            reference=dlg["teacher"]
            errors.append(interval_check([v["bits"] for v in docs_],[v["bits"] for v in reference["documents"][lang]],
                                         [v["bytes"] for v in docs_],20261214,ds[name][lang]["likelihood"]))
            def exact(x):
                from research.tenfold.dialogue_eval import score_reply
                return [all(score_reply(v["text"],v["answer"])["exact"] for v in pair["rows"]) for pair in x["questions"][lang]]
            errors.append(interval_check(exact(row),exact(reference),[1]*len(row["questions"][lang]),20261214,ds[name][lang]["free"]))
    ext=json.loads((OUT/"external-rows.json").read_text())
    scores=json.loads((OUT/"external.json").read_text())["models"]
    for name,row in ext.items():
        for lang,qs in row.items():
            def rotations(records):
                return [sum(v["gold"]==v["choice"] for v in q["rotations"])/4 for q in records]
            reference=ext["reference" if name in ("reference","micro") else "teacher"][lang]
            errors.append(interval_check(rotations(qs),rotations(reference),[1]*len(qs),20261215,scores[name][lang]))
    # Count stored, independent scalars directly from the safetensors header.
    from safetensors import safe_open
    by_component={}
    for arm,folder in [("reference",Path("docs/model")),("student",WORK/results["selected"]),("flat",WORK/"flat")]:
        parts={}
        with safe_open(folder/"story.safetensors",framework="np") as f:
            for k in f.keys():
                component=k.split(".")[0]
                parts[component]=parts.get(component,0)+math.prod(f.get_slice(k).get_shape())
        assert sum(parts.values())==json.loads((folder/"release.json").read_text())["parameters"]
        by_component[arm]=parts
    write(OUT/"recount.json",dict(verified_intervals=len(errors),max_interval_drift=max(errors),parameters_by_component=by_component,result=checksum(OUT/"result.json"),cpu=cpu,fixture_queries=num,
          training_sha256=meta["train_sha256"],fully_covered=sum(r["length"]==r["longest"] for r in spans[:n]),
          repeated_spans=spans[:n],sample_spans={name:spans[n+4*i:n+4*(i+1)] for i,name in enumerate(names)},subsets=levels))


if __name__=="__main__":
    main()
