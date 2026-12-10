"""Lock development choices, then measure paired document likelihood."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from radial.train import Positions, evaluate
from research.sweep import write


def select():
    from research.parity import OUT, CONFIGS, CONTROLS, DOMAINS, sha
    ranks, choices, pins = {}, {}, {}
    for domain in DOMAINS:
        losses = {}
        for name in CONFIGS + CONTROLS:
            path = OUT/f"dev-{domain}-{name}.json"
            fit = json.loads(path.read_text())
            assert fit["seed"] == 707 and fit["name"] == name
            losses[name] = fit["endpoints"]["updates"]["validation_nll"]
            pins[path.name] = sha(path)
        choices[domain] = min(CONFIGS,key=losses.__getitem__)
        ranks[domain] = losses
    write(OUT/"selection.json",dict(choices=choices,validation=ranks,files=pins,reservation=sha(OUT/"reservation.json")))
    print(choices)


def contrast(candidate, control, sizes):
    # Three model seeds predict the same original documents.
    data = np.asarray(candidate, dtype=np.float64)
    base = np.asarray(control, dtype=np.float64)
    assert np.array_equal(data[:,:,0],base[:,:,0])
    tokens = data[0,:,0]
    assert np.all(data[:,:,0]==tokens) and len(tokens)==len(sizes)
    delta = (data[:,:,1]-base[:,:,1]).mean(axis=0)
    draws = np.random.Generator(np.random.PCG64(7321)).integers(0,len(tokens),(10000,len(tokens)))
    ratios = np.exp(delta[draws].sum(axis=1)/tokens[draws].sum(axis=1))
    lower,upper = np.quantile(ratios,[.025,.975])
    return dict(ratio=math.exp(delta.sum()/tokens.sum()),ci=[lower,upper],
                excess_bits_per_byte=delta.sum()/sum(sizes)/math.log(2),
                seed_ratios=np.exp((data[:,:,1]-base[:,:,1]).sum(axis=1)/tokens.sum()).tolist(),
                parity=bool(upper<=1.01),superior=bool(upper<1.))


def score_domain(domain,data):
    from research.parity import OUT, LOCAL, CONTROLS, DOMAINS, sha, model_for
    selection=json.loads((OUT/"selection.json").read_text())
    assert sha(OUT/"reservation.json")==selection["reservation"]
    # Validate every weight and training receipt before accessing the test panel.
    for task in DOMAINS:
        for seed in (101,202,303):
            for name in [selection["choices"][task],*CONTROLS]:
                prefix=f"fit-{task}-{seed}-{name}"
                fit=json.loads((OUT/(prefix+".json")).read_text())
                for label,endpoint in fit["endpoints"].items():
                    assert sha(LOCAL/(prefix+"-"+label+".safetensors"))==endpoint["weights"]
    _,_,enc,prior,full,raw = data
    panel=json.loads((OUT/"reservation.json").read_text())["panels"]["python" if domain=="python" else "wiki"]
    names, external, sizes = [],[],[]
    for row in panel:
        if row["cohort"]!=1: continue
        path=LOCAL/"texts"/row["prefix_sha256"]
        assert sha(path)==row["prefix_sha256"]
        names.append(row["name"])
        external.append(path.read_bytes().decode("utf8"))
        sizes.append(row["bytes"])
    cand=selection["choices"][domain]
    for split,texts,addresses in [("external",external,names),("historical",[r[2] for r in raw["test"]],[r[0] for r in raw["test"]])]:
        docs=[]
        for text in texts:
            ids=enc.encode(text).ids
            if enc.decode(ids)!=text: raise ValueError("Tokenizer failed roundtrip")
            docs.append(np.array([len(prior)-1,*ids,len(prior)-1],dtype=np.int64))
        positions=Positions(docs,[full],"cuda:0")
        ledger={}
        report={}
        for label in ("updates","time"):
            table={}
            for name in [cand,*CONTROLS]:
                rows=[]
                for seed in (101,202,303):
                    prefix=f"fit-{domain}-{seed}-{name}"
                    model=model_for(name,prior).cuda()
                    model.load_state_dict(load_file(str(LOCAL/(prefix+"-"+label+".safetensors"))))
                    rows.append(evaluate(model,positions)["documents"])
                    del model
                table[name]=rows
            ledger[label]=table
            metrics={name:contrast(table[cand],table[name],[len(t.encode()) for t in texts]) for name in CONTROLS}
            means={}
            for name,rows in table.items():
                a=np.asarray(rows)
                means[name]=float(np.exp(a[:,:,1].sum()/a[:,:,0].sum()))
            report[label]=dict(comparisons=metrics,perplexity=means)
        prefix=OUT/f"{domain}-{split}"
        write(prefix.with_suffix(".rows.json"),dict(documents=addresses,conditions=ledger))
        write(prefix.with_suffix(".json"),dict(candidate=cand,documents=len(texts),tokens=sum(len(a)-1 for a in docs),report=report,ledger=sha(prefix.with_suffix(".rows.json"))))
        print(domain,split,report["updates"]["comparisons"]["flat"],flush=True)

if __name__=="__main__":
    select()
