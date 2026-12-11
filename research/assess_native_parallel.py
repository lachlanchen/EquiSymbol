"""Replay native translation and reading on source-disjoint sentences and articles."""
from collections import defaultdict
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from radial.native_chat import restore
from radial.native_decode import generate_cached
from research.assess_native_copy import answers as article_answers, score as article_score
from research.native_copy_data import WORK as READING
from research.native_parallel_data import PUBLIC,RUN,WORK,prompt,read,sha,write
from research.native_transfer import chrf, measure, normalized
from research.train_native_parallel import parent_folder
from research.train_native_dialogue import Conversations
from research.native_glyph_data import TEXT, WINDOW


def emit(directory, archive, panel):
    model,tok,state=restore(directory)
    results=[]
    start=time.monotonic()
    for row in panel:
        for source,target in (("en","zh"),("zh","en")):
            request=prompt(row[source],target)
            output,_=generate_cached(model,tok,[("user",request)],None,128)
            results.append(dict(key=row["key"],corpus=row["corpus"],target=target,text=output["text"],
                                ids=output["ids"],stop=output["stop"]))
    temp=archive.with_suffix(".partial")
    temp.write_bytes(gzip.compress("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results).encode(),mtime=0))
    temp.replace(archive)
    return dict(weights=state["weights"],answers=sha(archive),rows=len(results),seconds=time.monotonic()-start)


def emissions(name, directory, weights, panel):
    if sha(directory/"model.safetensors")!=weights:
        raise ValueError("Translation model differs")
    archive=WORK/(name+"-translations.jsonl.gz")
    record=WORK/(name+"-inference.json")
    with (WORK/(name+"-inference.lock")).open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not record.is_file():
            write(record,emit(directory,archive,panel))
        metadata=read(record)
        if metadata["weights"]!=weights or sha(archive)!=metadata["answers"] or metadata["rows"]!=len(panel)*2:
            raise ValueError("Translation output closure differs")
    return archive,metadata


def freeze_parent():
    torch.set_num_threads(1)
    parent,weights=parent_folder()
    prep=read(PUBLIC/"data.json")
    if read(WORK/"owner.json")["parent"]!=weights or sha(WORK/"held.json")!=prep["files"]["held.json"]:
        raise ValueError("Bilingual run inputs differ")
    _,meta=emissions("parent",parent,weights,read(WORK/"held.json"))
    print("Frozen original parent translations",meta["rows"],meta["weights"],flush=True)


def scores(archive, panel):
    rows=[json.loads(r) for r in gzip.decompress(archive.read_bytes()).splitlines()]
    expected=[(r["key"],lang) for r in panel for lang in ("zh","en")]
    if [(r["key"],r["target"]) for r in rows]!=expected:
        raise ValueError("Translation case order or count differs")
    originals={r["key"]:r for r in panel}
    groups=defaultdict(list)
    for r in rows:
        groups[(r["corpus"],r["target"])].append(r)
    result={};individual={}
    for (corpus,language),cases in groups.items():
        tag=corpus+"/"+language
        values=[];swapped=[];exact=ended=0
        for i,r in enumerate(cases):
            ref=originals[r["key"]][language]
            values.append(chrf(r["text"],ref))
            other=originals[cases[(i+1)%len(cases)]["key"]][language]
            swapped.append(chrf(r["text"],other))
            ended+=r["stop"]=="eos"
            exact+=r["stop"]=="eos" and normalized(r["text"])==normalized(ref)
        individual[tag]=values
        result[tag]=dict(n=len(cases),chrf=float(np.mean(values)),exchanged_reference_chrf=float(np.mean(swapped)),
                         exact=exact,eos=ended)
    return result,individual


@torch.inference_mode()
def general_retention(checkpoint):
    model,_,state=restore(checkpoint)
    dev=np.load(TEXT/"dev_tokens.npy",mmap_mode="r")
    losses=[]
    for first in range(0,64,8):
        values=np.stack([dev[j*1024:j*1024+WINDOW+1] for j in range(first,first+8)])
        tokens=torch.from_numpy(values.astype(np.int64))
        loss,_=model.loss(tokens[:,:-1],tokens[:,1:])
        losses.append(float(loss))
    conversation=Conversations("dev")
    groups=defaultdict(dict)
    for domain,row in conversation.held():
        x,y,_=conversation.tensors([row])
        loss,_=model.loss(x,y)
        groups[domain][row[-1]]=float(loss)
    return dict(weights=state["weights"],language_nats=float(np.mean(losses)),tokens=64*WINDOW,
                tree_nats=dict(groups),means={k:float(np.mean(list(rows.values()))) for k,rows in groups.items()})


def evaluate():
    torch.set_num_threads(1)
    prep=read(PUBLIC/"data.json");fit=read(WORK/"fit.json")
    parent,pin=parent_folder()
    if fit["parent"]!=pin or sha(WORK/"held.json")!=prep["files"]["held.json"]:
        raise ValueError("Data or predecessor binding differs")
    panel=read(WORK/"held.json")
    results={}; per={}; timings={}
    for name,directory,weights in (("parent",parent,pin),("candidate",WORK/"terminal",fit["weights"])):
        arc,meta=emissions(name,directory,weights,panel)
        timings[name]=meta
        results[name],per[name]=scores(arc,panel)
    intervals={}
    for tag in per["parent"]:
        d=np.array(per["candidate"][tag])-np.array(per["parent"][tag])
        rng=np.random.default_rng(612128)
        boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
        intervals[tag]=dict(delta=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
    improved={}
    for language in ("en","zh"):
        tags=["opus/"+language,"flores/"+language]
        improved[language]=all(t in intervals and intervals[t]["delta"]>=.02 for t in tags) and any(
                             intervals[t]["ci95"][0]>0 for t in tags)

    baseline=read(READING/"selection.json")
    arm="reader" if baseline["qualified"] else "parent"
    if baseline["outputs"][arm]["weights"]!=pin:
        raise ValueError("Article or visual baseline differs")
    a=WORK/"article-answers.jsonl.gz"
    timing=WORK/"article-inference.json"
    article_panel=read(READING/"held.json")
    if sha(READING/"held.json")!=read(Path("evidence/native-glyph-v1/source-copy/data.json"))["files"]["held.json"]:
        raise ValueError("Article panel differs")
    if not timing.exists():
        write(timing,article_answers(WORK/"terminal",a,article_panel))
    actual=read(timing)
    if actual["weights"]!=fit["weights"] or actual["answers"]!=sha(a):
        raise ValueError("Article answers differ")
    articles,_=article_score(a,article_panel)
    transfer=WORK/"candidate-transfer.json"
    if not transfer.is_file():
        measure(WORK/"terminal",transfer)
    if baseline["qualified"]:
        parent_transfer=READING/"reader-transfer.json"
    else:
        preferred=read(RUN/"dialogue/preferred.json")["preferred"]
        parent_transfer=RUN/"dialogue"/(preferred+"-transfer.json")
    visual=read(transfer); prior=read(parent_transfer)
    if visual["weights"]!=fit["weights"] or prior["weights"]!=pin:
        raise ValueError("Visual transfer weights differ")
    retention={k:visual["totals"][k]["exact"]>=prior["totals"][k]["exact"]-1 for k in ("duan_full","duan_partial","unseen_font")}
    for lang in ("en","zh"):
        before=baseline["metrics"][arm][lang]["original"];after=articles[lang]["original"]
        retention["reading_"+lang]=bool(after["exact"]>=before["exact"]-1 and after["f1"]>=before["f1"]-.02)
    general={}
    for arm_name,folder,expected in (("parent",parent,pin),("candidate",WORK/"terminal",fit["weights"])):
        dest=WORK/(arm_name+"-general.json")
        if not dest.exists():
            write(dest,general_retention(folder))
        general[arm_name]=read(dest)
        if general[arm_name]["weights"]!=expected:
            raise ValueError("General-language comparison used another checkpoint")
    old,new=general["parent"],general["candidate"]
    retention["general_text"]=new["language_nats"]<=old["language_nats"]+.12
    if set(old["means"])!=set(new["means"]):
        raise ValueError("Conversation validation domains differ")
    for domain in old["means"]:
        if set(old["tree_nats"][domain])!=set(new["tree_nats"][domain]):
            raise ValueError("Held tree set differs")
        retention["conversation_"+domain]=new["means"][domain]<=old["means"][domain]+.15
    enough=all(prep["external"]["admitted"].get(c,0)>=32 for c in ("opus","flores"))
    qualified=bool(enough and all(improved.values()) and all(retention.values()))
    write(WORK/"selection.json",dict(qualified=qualified,parent=pin,weights=fit["weights"],fit=sha(WORK/"fit.json"),data=sha(PUBLIC/"data.json"),
          translation=results,paired=intervals,improvement=improved,sufficient=enough,retention=retention,articles=articles,
          general={arm:{"language_nats":g["language_nats"],"means":g["means"]} for arm,g in general.items()},
          article_replies=actual,visual=sha(transfer),parent_visual=sha(parent_transfer),inference=timings))
    print("Parallel translation complete",qualified,intervals,retention,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-parent",action="store_true")
    if parser.parse_args().freeze_parent:
        freeze_parent()
    else:
        evaluate()
