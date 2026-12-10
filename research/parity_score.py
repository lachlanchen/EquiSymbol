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
    corpus_dir="sweep" if domain in ("python","wiki") else "scale"
    tokenizer_pin=json.loads(Path(f"evidence/{corpus_dir}/{domain}-corpus.json").read_text())["tokenizer_sha256"]
    import hashlib
    if hashlib.sha256(enc.to_str().encode()).hexdigest()!=tokenizer_pin:raise ValueError("Tokenizer differs from training corpus release")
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
        cache=document_cache(docs,positions.ar.device) if split=="external" else None
        ledger={}
        report={}
        for label in ("updates","time"):
            table={}
            for name in [cand,*CONTROLS]:
                rows=[]
                adapted=[]
                for seed in (101,202,303):
                    prefix=f"fit-{domain}-{seed}-{name}"
                    model=model_for(name,prior).cuda()
                    state=load_file(str(LOCAL/(prefix+"-"+label+".safetensors")))
                    for key in ("address","inverse","logprior","root_prior","slot_prior","frequency_rank"):
                        if key in state and not torch.equal(state[key],model.state_dict()[key].cpu()):
                            raise ValueError("Training vocabulary mismatch in "+prefix+" "+key)
                    model.load_state_dict(state)
                    rows.append(evaluate(model,positions)["documents"])
                    if cache is not None and name in (cand,"flat"):
                        adapted.append(adapted_likelihood(model,positions,cache))
                    del model
                table[name]=rows
                if adapted: table[name+"+cache"]=adapted
            if cache is not None:
                table["two-model"]=protected(table[cand+"+cache"],table["flat+cache"])
            ledger[label]=table
            metrics={name:contrast(table[cand],table[name],[len(t.encode()) for t in texts]) for name in CONTROLS}
            means={}
            for name,rows in table.items():
                a=np.asarray(rows)
                means[name]=float(np.exp(a[:,:,1].sum()/a[:,:,0].sum()))
            online={}
            if cache is not None:
                for arm in (cand+"+cache","two-model"):
                    for ctrl in ("flat","flat+cache"):
                        online[arm+" vs "+ctrl]=contrast(table[arm],table[ctrl],sizes)
            report[label]=dict(comparisons=metrics,perplexity=means,online=online)
        prefix=OUT/f"{domain}-{split}"
        write(prefix.with_suffix(".rows.json"),dict(documents=addresses,conditions=ledger))
        write(prefix.with_suffix(".json"),dict(candidate=cand,documents=len(texts),tokens=sum(len(a)-1 for a in docs),report=report,ledger=sha(prefix.with_suffix(".rows.json"))))
        print(domain,split,report["updates"]["comparisons"]["flat"],flush=True)

if __name__=="__main__":
    select()


def document_cache(docs,device):
    from radial.document import Cache
    rows=[]
    for doc in docs:
        cache=Cache()
        for token,target in zip(doc[:-1].tolist(),doc[1:].tolist()):
            rows.append(cache.coefficients(token,target))
            cache.observe(token,target)
    return torch.as_tensor(np.asarray(rows),device=device)


@torch.inference_mode()
def adapted_likelihood(model,positions,cache):
    from radial.train import BATCH
    result={}
    model.eval()
    for i in range(0,len(positions.windows),BATCH):
        group=positions.windows[i:i+BATCH]
        starts,lengths,_=zip(*group)
        starts=torch.tensor(starts,device=positions.ar.device)
        lengths=torch.tensor(lengths,device=positions.ar.device)
        p=model.logp(*positions.get(starts,lengths)).double().exp()
        coeff=cache[starts[:,None]+torch.minimum(positions.ar,lengths[:,None]-1)]
        losses=-(coeff[:,:,0]*p+coeff[:,:,1]).log()
        values=(losses*(positions.ar<lengths[:,None])).sum(-1).tolist()
        for (_,n,idx),value in zip(group,values):
            row=result.setdefault(idx,[0,0.])
            row[0]+=n
            row[1]+=value
    return list(result.values())


def protected(radial,flat):
    a,b=np.asarray(radial),np.asarray(flat)
    np.testing.assert_array_equal(a[:,:,0],b[:,:,0])
    joint=math.log(2)-np.logaddexp(-a[:,:,1],-b[:,:,1])
    assert np.all(joint<=np.minimum(a[:,:,1],b[:,:,1])+math.log(2)+1e-9)
    return np.stack((a[:,:,0],joint),axis=-1).tolist()
