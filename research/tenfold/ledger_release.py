"""Recount the recorded free outputs and ship the independent record reader."""
import json
from pathlib import Path

import numpy as np
import torch

from radial.read_record import read
from radial.story_runtime import load
from research.chat_assets import checksum
from research.story.train import write
from research.tenfold.ledger_data import OUT,WORK,SEED,TASKS,cases
from research.tenfold.package import archive, copy_release


def main():
    torch.set_num_threads(1)
    result=json.loads((OUT/"result.json").read_text())
    assert checksum(OUT/"pairs.json")==result["pairs"]
    original=cases()
    saved=json.loads((OUT/"pairs.json").read_text())
    both={}
    replays=[]
    packages={}
    for name in ("small","large"):
        folder=WORK/name
        answers=json.loads((OUT/(name+"-answers.json")).read_text())
        model,codec=load(folder)
        assert len(answers)==2*len(original)
        both[name]=[]
        for i,(case,recorded) in enumerate(zip(original,saved,strict=True)):
            assert case["records"]==[tuple(row) for row in recorded["records"]]
            passed=True
            for v,(prompt,target) in enumerate(case["records"]):
                response=answers[2*i+v]
                accepted=response["text"].strip().lower()==target.lower() and response["stop"]=="eos"
                passed=passed and accepted
                if i in (0,1,2,3,4,5,765,766,767):
                    record,question=prompt.removesuffix("\nAnswer:").split("\nQuestion: ")
                    actual=read(model,codec,record,question)
                    if actual!={"answer":response["text"].strip(),"stop":response["stop"]}:
                        raise ValueError({"cpu":actual,"gpu":response})
                    replays.append(dict(model=name,pair=i,side=v,**actual))
            assert passed==recorded[name]
            both[name].append(int(passed))
        packages[name]=archive(folder,Path(".local/tenfold/packages")/("equisymbol-records-"+name+".tar.gz"))
    for level in ("familiar","unseen"):
        indices=[i for i,c in enumerate(original) if c["level"]==level]
        d=np.array(both["small"])[indices]-np.array(both["large"])[indices]
        groups=d.reshape(128,3).sum(axis=1)
        rng=np.random.default_rng(SEED)
        draws=rng.integers(128,size=(10000,128))
        ci=np.percentile(groups[draws].sum(axis=1)/384,[2.5,97.5])
        assert np.max(np.abs(ci-result["levels"][level]["ci"]))<1e-12
        for name in both:
            for task in TASKS:
                assert sum(both[name][i] for i in indices if original[i]["task"]==task)==result["levels"][level]["counts"][name][task]
    copy_release(WORK/"small",Path("docs/records/model"))
    write(OUT/"downloads.json",packages)
    write(OUT/"replay.json",dict(pairs=len(original),cpu_replays=replays,result=checksum(OUT/"result.json"),
          counts_and_intervals_match=True,models=packages))


if __name__=="__main__":
    main()
