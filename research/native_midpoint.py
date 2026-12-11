"""Freeze and evaluate the registered arithmetic midpoint of two native checkpoints."""
import argparse
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from research.assess_native_copy import answers, score
from research.assess_native_parallel import emit, general_retention, scores
from research.native_copy_data import WORK as READING
from research.native_midpoint_data import PUBLIC, WORK, PRIOR, PARALLEL, RUN, read, write, sha
from research.native_transfer import measure
from research.train_native_parallel import parent_folder


def midpoint(parent, candidate):
    if set(parent)!=set(candidate):
        raise ValueError("Checkpoints have different parameters")
    result={}
    for name, left in parent.items():
        right=candidate[name]
        if left.dtype!=right.dtype or left.shape!=right.shape:
            raise ValueError("Incompatible tensor "+name)
        if left.is_floating_point():
            merged=((left.float()+right.float())/2).to(left.dtype)
            if not torch.isfinite(merged).all():
                raise ValueError("Nonfinite midpoint "+name)
        else:
            if not torch.equal(left,right):
                raise ValueError("Nontrainable assets differ: "+name)
            merged=left
        result[name]=merged.contiguous()
    return result


def freeze():
    torch.set_num_threads(1)
    parent,parent_hash=parent_folder()
    candidate=PRIOR/"terminal"
    last=read(PRIOR/"selection.json")
    for folder,w in ((parent,parent_hash),(candidate,last["weights"])):
        if read(folder/"release.json")["weights"]!=w or sha(folder/"model.safetensors")!=w:
            raise ValueError("Checkpoint binding differs")
    if last["parent"]!=parent_hash:
        raise ValueError("The full update does not share the enrolled parent")
    out=WORK/"terminal";out.mkdir(parents=True,exist_ok=True)
    if (WORK/"fit.json").exists():
        rec=read(WORK/"fit.json")
        if rec["parent"]!=parent_hash or rec["bilingual"]!=last["weights"] or rec["weights"]!=sha(out/"model.safetensors"):
            raise ValueError("Completed midpoint differs")
        return
    started=time.monotonic()
    result=midpoint(load_file(str(parent/"model.safetensors")),load_file(str(candidate/"model.safetensors")))
    original=read(candidate/"release.json")
    scratch=out/"model.partial"
    save_file(result,str(scratch),metadata=dict(model="EquiSymbol Native Glyph LM",initialization="random",step=str(original["step"]),update="arithmetic midpoint"))
    scratch.replace(out/"model.safetensors")
    pin=sha(out/"model.safetensors")
    write(out/"release.json",dict(**{k:v for k,v in original.items() if k not in ("weights","parent")},
        weights=pin,parent=parent_hash,bilingual=last["weights"],coefficient=.5))
    write(WORK/"fit.json",dict(weights=pin,parent=parent_hash,bilingual=last["weights"],coefficient=.5,
          protocol=sha(PUBLIC/"protocol.md"),previous_decision=sha(PRIOR/"selection.json"),
          seconds=time.monotonic()-started,optimizer_updates=0,step=original["step"],tensor_count=len(result)))
    print("Midpoint",pin,flush=True)


def evaluate():
    torch.set_num_threads(1)
    source=read(PUBLIC/"data.json")
    fit=read(WORK/"fit.json")
    if source["panel"]!=sha(WORK/"held.json") or source["protocol"]!=fit["protocol"]:
        raise ValueError("New panel differs")
    panel=read(WORK/"held.json")
    expected=[(r["key"],r["corpus"],r["index"],r["rank"]) for r in source["ids"]]
    if expected!=[(r["key"],r["corpus"],r["index"],r["rank"]) for r in panel]:
        raise ValueError("Published row order differs")
    parent,pin=parent_folder();candidate=WORK/"terminal"
    totals={};individual={};bindings={}
    for arm,folder,w in (("parent",parent,pin),("midpoint",candidate,fit["weights"])):
        if sha(folder/"model.safetensors")!=w:
            raise ValueError("Evaluation weights differ")
        dest=WORK/(arm+"-translations.jsonl.gz");record=WORK/(arm+"-inference.json")
        if not record.is_file():
            write(record,emit(folder,dest,panel))
        binding=read(record)
        if binding["rows"]!=2*len(panel) or binding["weights"]!=w or binding["answers"]!=sha(dest):
            raise ValueError("Responses differ")
        bindings[arm]=binding
        totals[arm],individual[arm]=scores(dest,panel)
    intervals={}
    for tag,values in individual["midpoint"].items():
        diff=np.asarray(values)-np.asarray(individual["parent"][tag])
        rng=np.random.default_rng(612129)
        draws=diff[rng.integers(len(diff),size=(10000,len(diff)))].mean(1)
        intervals[tag]=dict(delta=float(diff.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())
    gains={}
    for lang in ("en","zh"):
        tags=["opus/"+lang,"flores/"+lang]
        gains[lang]=all(t in intervals and intervals[t]["delta"]>=.02 for t in tags) and any(intervals[t]["ci95"][0]>0 for t in tags)

    original=read(PRIOR/"selection.json")
    if original["parent"]!=pin or original["weights"]!=fit["bilingual"]:
        raise ValueError("Previous selection differs")
    general_file=WORK/"general.json"
    if not general_file.is_file():
        write(general_file,general_retention(candidate))
    general=read(general_file);previous=read(PRIOR/"parent-general.json")
    if general["weights"]!=fit["weights"] or previous["weights"]!=pin or set(general["means"])!=set(previous["means"]):
        raise ValueError("Conversation or parent differs")
    retention={"general_text":general["language_nats"]<=previous["language_nats"]+.12}
    for domain in general["means"]:
        if set(previous["tree_nats"][domain])!=set(general["tree_nats"][domain]):
            raise ValueError("Different conversation trees")
        retention["conversation_"+domain]=general["means"][domain]<=previous["means"][domain]+.15

    reading=read(READING/"selection.json")
    earlier="reader" if reading["qualified"] else "parent"
    if reading["outputs"][earlier]["weights"]!=pin or sha(READING/"held.json")!=read(Path("evidence/native-glyph-v1/source-copy/data.json"))["files"]["held.json"]:
        raise ValueError("Reading parent or panel differs")
    articles=read(READING/"held.json")
    arc=WORK/"article-answers.jsonl.gz";rec=WORK/"article-inference.json"
    if not rec.is_file():
        write(rec,answers(candidate,arc,articles))
    meta=read(rec)
    if meta["weights"]!=fit["weights"] or meta["answers"]!=sha(arc) or meta["rows"]!=reading["outputs"][earlier]["rows"]:
        raise ValueError("Incomplete reading output")
    measures,_=score(arc,articles)
    for lang in ("en","zh"):
        before=reading["metrics"][earlier][lang]["original"];after=measures[lang]["original"]
        retention["reading_"+lang]=bool(after["exact"]>=before["exact"]-1 and after["f1"]>=before["f1"]-.02)
    visual=WORK/"transfer.json"
    if not visual.is_file():
        measure(candidate,visual)
    prior_visual=READING/"reader-transfer.json" if reading["qualified"] else RUN/"dialogue"/(read(RUN/"dialogue/preferred.json")["preferred"]+"-transfer.json")
    before=read(prior_visual);after=read(visual)
    if before["weights"]!=pin or after["weights"]!=fit["weights"]:
        raise ValueError("Visual comparison differs")
    for name in ("duan_full","duan_partial","unseen_font"):
        retention[name]=after["totals"][name]["exact"]>=before["totals"][name]["exact"]-1
    enough=all(source["admitted"].get(c,0)>=32 for c in ("opus","flores"))
    qualified=bool(enough and all(gains.values()) and all(retention.values()))
    write(WORK/"selection.json",dict(qualified=qualified,weights=fit["weights"],parent=pin,bilingual=fit["bilingual"],
        fit=sha(WORK/"fit.json"),data=sha(PUBLIC/"data.json"),translation=totals,paired=intervals,improvement=gains,sufficient=enough,
        retention=retention,general={k:general[k] for k in ("means","language_nats")},articles=measures,
        inference=bindings,article_replies=meta,visual=sha(visual),parent_visual=sha(prior_visual)))
    print("Midpoint evaluated",qualified,gains,retention,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","evaluate"))
    action=parser.parse_args().action
    (freeze if action=="freeze" else evaluate)()
