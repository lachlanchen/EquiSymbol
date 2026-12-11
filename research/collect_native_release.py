"""Collect independently reloadable terminal weights and measured native results."""
import fcntl
import os
from pathlib import Path
import shutil

import numpy as np

from radial.native_glyph import ASSETS
from research.native_dialogue_data import WORK
from research.native_glyph_data import RUN, PUBLIC, put, read, sha
from research.native_terminal import verified_terminal


def copy_atomic(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp=destination.with_suffix(".collecting")
    shutil.copyfile(source,tmp)
    if sha(tmp)!=sha(source):
        raise ValueError(f"Copied file differs: {source}")
    os.replace(tmp,destination)


def collect():
    if not verified_terminal(RUN):
        raise ValueError("Base training is incomplete")
    decision=read(WORK/"preferred.json")
    if sha(WORK/"decision.json")!=decision["decision"]:
        raise ValueError("Decision evidence differs")
    for name in ("base","candidate"):
        if sha(WORK/(name+"-transfer.json"))!=decision[name+"_transfer"]:
            raise ValueError(f"{name} source-transfer evidence differs")
    selected=decision["preferred"]
    if selected not in {"base","candidate"}:
        raise ValueError("Unknown checkpoint selection")
    directory=RUN/"terminal" if selected=="base" else WORK/"terminal"
    release=read(directory/"release.json")
    expected=decision["parent"] if selected=="base" else decision["candidate"]
    if release["weights"]!=expected or sha(directory/"model.safetensors")!=expected:
        raise ValueError("Selected weights differ")
    parent,candidate=read(WORK/"parent.json"),read(WORK/"candidate.json")
    human={}
    for name, before in parent["rows"].items():
        after=candidate["rows"][name]
        delta=np.asarray(after)-np.asarray(before)
        rng=np.random.default_rng(612124)
        ci=np.quantile(delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(axis=1),[.025,.975])
        human[name]={"held_trees":len(delta),"base_nats":parent["means"][name],
                     "candidate_nats":candidate["means"][name],"paired_delta_ci95":ci.tolist()}
    receipts=PUBLIC/"terminal"
    for name in ("preferred","decision","base-test","candidate-test","base-transfer","candidate-transfer"):
        copy_atomic(WORK/(name+".json"),receipts/(name+".json"))
    end=read(RUN/"exit.json")
    development=read(RUN/f"dev-{end['step']:08d}.json")
    if development["step"]!=end["step"]:
        raise ValueError("Terminal development step differs")
    copy_atomic(RUN/f"dev-{end['step']:08d}.json",receipts/"base-development.json")
    put(receipts/"training.json",dict(base=end,parameters=read(RUN/"owner.json")["parameters"],
                                    dialogue=read(WORK/"decision.json"),human=human,
                                    selected=selected,selected_weights=expected))
    for name in ("base","candidate"):
        src=RUN/("public-qa-"+name)
        if not (src/"result.json").exists():
            continue
        expected_qa=decision["parent"] if name=="base" else decision["candidate"]
        qa=read(src/"result.json")
        if qa["weights"]!=expected_qa or sha(src/"answers.jsonl.gz")!=qa["answers"]:
            raise ValueError(f"Public QA does not describe {name}")
        for file in ("result.json","answers.jsonl.gz","exposure-scores.json"):
            copy_atomic(src/file,receipts/("public-qa-"+name)/file)
    copy_atomic(directory/"model.safetensors",ASSETS/"model.safetensors")
    put(ASSETS/"release.json",dict(**release,stage=selected,tokenizer=sha(ASSETS/"tokenizer.json"),
                                   selection=sha(receipts/"preferred.json")))
    print("Collected",selected,release["step"],expected,flush=True)


if __name__=="__main__":
    from research.collect_native_parallel import collect as collect_parallel
    from research.collect_native_copy import collect_reader
    with (RUN/"collection.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        collect()
        collect_reader()
        collect_parallel()
