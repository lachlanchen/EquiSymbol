"""Evaluate native conditional likelihood on the full zero-shot ARC-Challenge test split."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from radial.native_chat import restore
from radial.native_glyph import codec
from research.native_copy_data import PRIOR, PUBLIC as COPY_PUBLIC, WORK, read, screen, write
from research.public_qa_data import FILES, RAW, norm, sha

OUT=Path("evidence/native-glyph-v1/arc-challenge")


def records(answers=False):
    path=RAW/"arc.parquet"
    if sha(path)!=FILES["arc.parquet"]:
        raise ValueError("ARC test split differs")
    table=pq.read_table(path,columns=["id","question","choices"]+(["answerKey"] if answers else []))
    rows=table.to_pylist()
    if len(rows)!=1172 or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("ARC source roster differs")
    return rows


def enroll():
    rows=records()
    tok=codec()
    pool=[{"key":r["id"],"passage":r["question"],"questions":[]} for r in rows]
    seen,counts,source_counts=screen(pool,tok)
    sys.path.insert(0,str(PRIOR/"deps"))
    import ahocorasick
    machine=ahocorasick.Automaton()
    addresses={}
    for row in rows:
        addresses.setdefault(norm(row["question"]),[]).append(row["id"])
    for pattern,keys in addresses.items():
        machine.add_word(pattern,keys)
    machine.make_automaton()
    data=read(COPY_PUBLIC/"data.json")
    for k in ("train.json","train.u16"):
        if sha(WORK/k)!=data["files"][k]:
            raise ValueError("Reading training inputs differ")
    packed=np.memmap(WORK/"train.u16",mode="r",dtype="<u2")
    windows=read(WORK/"train.json")
    reader_hits=set()
    for off,p,n,_ in windows:
        text=tok.decode(packed[off:off+p+n].tolist(),skip_special_tokens=False)
        for _,ids in machine.iter(norm(text)):
            reader_hits.update(ids)
    write(OUT/"roster.json",dict(test=FILES["arc.parquet"],protocol=sha(OUT/"protocol.md"),ids=[x["id"] for x in rows],
         training_records={**counts,"reading":len(windows)},per_source_matches={**source_counts,"reading":len(reader_hits)},
         matched=sorted(seen|reader_hits)))


@torch.inference_mode()
def likelihoods(model,tok,prompt,choices):
    prefix=tok.encode(prompt,add_special_tokens=False).ids
    ids=[tok.encode(prompt+" "+c,add_special_tokens=False).ids for c in choices]
    if any(s[:len(prefix)]!=prefix or len(s)<=len(prefix) or len(s)>model.cfg.context for s in ids):
        raise ValueError("Token boundary or context size differs")
    width=max(map(len,ids))-1
    x=torch.zeros((len(ids),width),dtype=torch.long)
    for j,s in enumerate(ids):
        x[j,:len(s)-1]=torch.tensor(s[:-1])
    states=model.hidden(x)
    first=len(prefix)-1
    memory=None
    if hasattr(model,"copy_head"):
        ptr=model.copy_head
        # This is a plain completion with no role delimiter; all real prompt positions can be copied.
        memory=ptr.memory(states,x,torch.full((len(ids),),len(prefix)+ptr.assistant_tail))
    result=[]
    for j,s in enumerate(ids):
        chosen=torch.tensor(s[first+1:])
        h=states[j,first:len(s)-1]
        logp=model.distribution(h).gather(1,chosen[:,None])[:,0]
        if memory is not None:
            single=tuple(v[j:j+1] for v in memory)
            prob,gate=ptr.attention(h[None],single)
            copied=(prob[0]*(single[1]==chosen[:,None])).sum(1)
            logp=torch.logaddexp(logp+torch.nn.functional.logsigmoid(-gate[0]),
                                 torch.log(copied)+torch.nn.functional.logsigmoid(gate[0]))
        result.append(float(logp.double().sum()))
    return result


def evaluate(checkpoint,destination):
    torch.set_num_threads(1)
    rows=records()
    roster=read(OUT/"roster.json")
    if roster["ids"]!=[r["id"] for r in rows] or roster["protocol"]!=sha(OUT/"protocol.md"):
        raise ValueError("Evaluation reservation differs")
    model,tok,state=restore(checkpoint)
    frozen=[]
    started=time.monotonic()
    for row in rows:
        choices=row["choices"]["text"]
        record={"id":row["id"],"lengths":list(map(len,choices))}
        for arm,question in (("question",row["question"]),("empty","")):
            record[arm]=likelihoods(model,tok,"Question: "+question+"\nAnswer:",choices)
        frozen.append(record)
    destination.mkdir(parents=True,exist_ok=True)
    archive=destination/"likelihoods.jsonl.gz"
    archive.write_bytes(gzip.compress("".join(json.dumps(x)+"\n" for x in frozen).encode(),mtime=0))
    gold={r["id"]:r["choices"]["label"].index(r["answerKey"]) for r in records(answers=True)}
    seen=set(roster["matched"])
    results={}
    for label,subset in (("all",frozen),("no_full_question_match",[r for r in frozen if r["id"] not in seen])):
        if not subset:
            continue
        summary={"n":len(subset),"chance":float(np.mean([1/len(r["lengths"]) for r in subset]))}
        for name,normalize in (("accuracy",False),("normalized",True)):
            votes={}
            for arm in ("question","empty"):
                votes[arm]=np.array([np.argmax(np.array(r[arm])/(r["lengths"] if normalize else 1))==gold[r["id"]] for r in subset])
            diff=votes["question"].astype(int)-votes["empty"].astype(int)
            rng=np.random.default_rng(612127)
            intervals=np.quantile(diff[rng.integers(len(diff),size=(10000,len(diff)))].mean(axis=1),[.025,.975])
            summary[name]=dict(correct=int(votes["question"].sum()),without_question=int(votes["empty"].sum()),
                gains=int((diff>0).sum()),losses=int((diff<0).sum()),paired_delta_ci95=intervals.tolist())
        results[label]=summary
    write(destination/"result.json",dict(step=state["step"],weights=state["weights"],roster=sha(OUT/"roster.json"),
          likelihoods=sha(archive),scores=results,seconds=time.monotonic()-started))
    print(results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    subs.add_parser("enroll")
    run=subs.add_parser("score")
    run.add_argument("checkpoint",type=Path)
    run.add_argument("destination",type=Path)
    args=parser.parse_args()
    if args.action=="enroll":
        enroll()
    else:
        evaluate(args.checkpoint,args.destination)
