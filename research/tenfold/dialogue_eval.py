"""Evaluate bilingual likelihood and actual greedy replies after checkpoint closure."""
import json
import math
import re
import time
import unicodedata

import torch
from torch.nn import functional as F

from radial.factored_minimind import FactoredMiniMind, reply
from research.chat_assets import checksum
from research.story.train import write
from research.tenfold.dialogue_data import HOME, OUT, dialogue
from research.tenfold.dialogue_train import SEED
from research.tenfold.evaluate import MiniMind
import numpy as np

OPEN = ["用两句话解释为什么晚上能看到月亮。","写两句短诗，写雨后的街道。",
        "Explain in two sentences why ice floats in water.","Write two lines about a bird waiting for spring."]


def normalize(s):
    return unicodedata.normalize("NFKC",s).strip().lower().rstrip("。.!！？?；;，, \t\n")


def score_reply(s,answer):
    norm=normalize(s); target=normalize(answer)
    prefix = norm.startswith(target)
    if prefix and target.isascii() and len(norm)>len(target) and norm[len(target)].isalnum():
        prefix=False
    return dict(exact=norm==target,prefix=prefix)


def paired(a,b,weights):
    diff=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    weights=np.asarray(weights)
    ix=np.random.default_rng(SEED).integers(len(diff),size=(10000,len(diff)))
    return dict(delta=float(diff.sum()/weights.sum()),ci=np.quantile(diff[ix].sum(1)/weights[ix].sum(1),[.025,.975]).tolist())


@torch.inference_mode()
def main():
    fit=json.loads((OUT/"fit.json").read_text())
    data=json.loads((OUT/"data.json").read_text())
    assert checksum(HOME/"test.json")==data["test_sha256"]
    held=json.loads((HOME/"test.json").read_text())
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    models={}
    for arm in ("teacher","initial","final"):
        native=arm=="teacher"
        if native:
            orig=MiniMind()
            model,tok=orig.net.cuda(),orig.codec
            del orig
        else:
            model,tok=FactoredMiniMind.load(HOME/arm)
            model=model.cuda()
            assert json.loads((HOME/arm/"release.json").read_text())==fit[arm]
        tic=time.monotonic()
        docs={}; questions={}
        for lang,rows in held.items():
            docs[lang]=[]
            for r in rows:
                prefix=tok.encode(dialogue(r["user"],tok),add_special_tokens=False)[-128:]
                answer=tok.encode(r["answer"],add_special_tokens=False)
                assert len(answer)<=128 and tok.decode(answer,clean_up_tokenization_spaces=False)==r["answer"]
                seq=torch.tensor([prefix+answer],device="cuda")
                x=seq[:,:-1]
                logits=model(x,use_cache=False).logits if native else model(x)
                nats=F.cross_entropy(logits[0,len(prefix)-1:].float(),seq[0,len(prefix):],reduction="none")
                docs[lang].append(dict(id=r["id"],tokens=len(answer),bytes=len(r["answer"].encode()),bits=float(nats.double().sum())/math.log(2)))
            qs=[]
            for item in data["probes"]:
                if item["lang"]!=lang:continue
                outputs=[]
                for pair in item["rows"]:
                    text,stop=reply(model,tok,pair["prompt"],32,teacher=native)
                    outputs.append(dict(**pair,text=text,stop=stop,**score_reply(text,pair["answer"])))
                qs.append(dict(id=item["id"],task=item["task"],rows=outputs))
            questions[lang]=qs
        samples=[]
        for prompt in OPEN:
            text,stop=reply(model,tok,prompt,96,teacher=native)
            samples.append(dict(prompt=prompt,text=text,stop=stop))
        models[arm]=dict(documents=docs,questions=questions,samples=samples,seconds=time.monotonic()-tic)
        print("evaluated bilingual",arm,flush=True)
        del model
        torch.cuda.empty_cache()
    write(OUT/"measurements.json",models)
    summary={}
    for name,rec in models.items():
        summary[name]={}
        for lang,rows in rec["documents"].items():
            baseline=models["teacher"]
            reference=baseline["documents"][lang]
            values=[d["bits"] for d in rows]; sizes=[d["bytes"] for d in rows]
            assert [r["id"] for r in rows]==[r["id"] for r in reference]
            ll=paired(values,[d["bits"] for d in reference],sizes)
            def counts(obj,label):
                return [int(all(r[label] for r in case["rows"])) for case in obj["questions"][lang]]
            good=counts(rec,"exact")
            qa=paired(good,counts(baseline,"exact"),[1]*len(good))
            summary[name][lang]=dict(n=len(rows),bytes=sum(sizes),bpb=sum(values)/sum(sizes),likelihood=ll,
                       exact_pairs=sum(good),prefix_pairs=sum(counts(rec,"prefix")),n_pairs=len(good),free=qa,
                       exact_individual=sum(r["exact"] for q in rec["questions"][lang] for r in q["rows"]),
                       pass_gate=ll["ci"][1]<=.01 and qa["ci"][0]>=-.05 and sum(good)*2>=len(good))
    write(OUT/"result.json",dict(models=summary,fit=checksum(OUT/"fit.json"),data=checksum(OUT/"data.json"),
                                 measurements=checksum(OUT/"measurements.json")))
    print("bilingual evaluation complete",flush=True)


if __name__=="__main__":
    main()
