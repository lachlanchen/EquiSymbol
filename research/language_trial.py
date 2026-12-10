"""Free line completion and supplied English sentence preferences."""
import json
from pathlib import Path
import tarfile

import numpy as np
import torch
from safetensors.torch import load_file

from radial.corpus import documents
from radial.runtime import Reader
from radial.train import Positions,evaluate
from research.parity import LOCAL,OUT,sha,prepared,model_for
from research.completion import syntax
from research.sweep import write


def checkpoint(domain,arm,prior):
    name=json.loads((OUT/"selection.json").read_text())["choices"][domain] if arm=="lexical" else arm
    prefix="fit-"+domain+"-101-"+name
    path=LOCAL/(prefix+"-updates.safetensors")
    expected=json.loads((OUT/(prefix+".json")).read_text())["endpoints"]["updates"]["weights"]
    if sha(path)!=expected:raise ValueError(path)
    model=model_for(name,prior)
    model.load_state_dict(load_file(str(path)))
    return model.eval(),expected


def grammar():
    archive=LOCAL/"blimp.tar.gz"
    if sha(archive)!="cbada5cc59b41798f0f0a6b2525166c7a1d82c4a40ed726c78810b898e1979f6":raise ValueError(archive)
    _,_,tok,prior,tables,_=prepared("wiki")
    texts=[]
    labels=[]
    with tarfile.open(archive) as z:
        for member in sorted(z.getmembers(),key=lambda row:row.name):
            if "/data/" not in member.name or not member.name.endswith(".jsonl"):continue
            records=[json.loads(line) for line in z.extractfile(member).read().splitlines()[:100]]
            for row in records:
                for k in ("sentence_good","sentence_bad"):
                    ids=tok.encode(row[k]).ids
                    texts.append(np.array([len(prior)-1,*ids,len(prior)-1],dtype=np.int64))
                labels.append([row["UID"],row["pairID"]])
    assert len(labels)==6700
    positions=Positions(texts,[tables],"cuda:0")
    by,raw,pins={},{},{}
    for arm in ("lexical","flat"):
        model,pins[arm]=checkpoint("wiki",arm,prior)
        rows=evaluate(model.cuda(),positions)["documents"]
        raw[arm]=rows
        for i,(label,_) in enumerate(labels):
            good,bad=rows[2*i][1],rows[2*i+1][1]
            count=by.setdefault(label,{}).setdefault(arm,[0,0,0])
            count[int(good==bad)+2*int(good>bad)]+=1
    assert len(by)==67
    write(OUT/"grammar.json",dict(pairs=labels,nats=raw,counts=by,weights=pins))


def code():
    readers={}
    pins={}
    prior=np.asarray(json.loads(Path("model/config.json").read_text())["prior"])
    for arm in ("lexical","flat"):
        reader=Reader()
        reader.model,pins[arm]=checkpoint("python",arm,prior)
        reader.release=pins[arm]
        readers[arm]=reader
    docs=documents(Path(".local/Python-3.12.8.tar.xz"))["test"]
    originals=json.loads(Path("evidence/completion.json").read_text())["rows"]
    results=[]; totals={k:dict(exact=0,compiles=0) for k in readers}
    for (name,source,text),row in zip(docs,originals):
        assert name==row["name"] and source==row["source"]
        if not row["eligible"]:continue
        number=row["line"]
        lines=text.splitlines(keepends=True)
        full_line=lines[number-1]
        indent=full_line[:len(full_line)-len(full_line.lstrip(" \t"))]
        prompt=("".join(lines[:number-1])+indent).encode()[-8192:].decode(errors="ignore")
        record=dict(name=name,line=number,target=row["target"])
        replacements=[]
        for arm,reader in readers.items():
            result=reader.complete(prompt,32,341)
            line=result["text"].partition("\n")[0].rstrip()
            replacements.append("".join([*lines[:number-1],indent+line+"\n",*lines[number:]]))
            record[arm]=dict(text=line,exact=line==row["target"],stop=result["finish_reason"])
        for arm,valid in zip(readers,syntax("/usr/bin/python3.12","compile",replacements)):
            result=record[arm]
            result["compiles"]=bool(valid and result["text"].strip() and not result["text"].lstrip().startswith("#"))
            for key in totals[arm]:totals[arm][key]+=result[key]
        results.append(record)
    assert len(results)==73
    write(OUT/"code-lines.json",dict(rows=results,summary=totals,weights=pins))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    grammar()
    code()
