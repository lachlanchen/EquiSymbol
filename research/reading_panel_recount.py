"""Recover answers and article-bootstrap intervals from separate source joins."""
from collections import Counter
from pathlib import Path
import json
import re
import string

import numpy as np
from transformers import AutoTokenizer

from research.chat_assets import CHECKPOINT,checksum
from research.span_data import source
from research.sweep import write


def words(text):
    text=text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(?:a|an|the)\b"," ",text).split()


def marks(prediction,references):
    v=words(prediction)
    grades=[]
    for reference in references:
        u=words(reference)
        overlap=sum((Counter(u)&Counter(v)).values())
        grades.append((int(u==v),2*overlap/(len(u)+len(v)) if u or v else 1.))
    return np.max(grades,axis=0)


def main():
    tok=AutoTokenizer.from_pretrained(CHECKPOINT,local_files_only=True)
    seen=set()
    for file in ("models/passage-reader/fit.json","models/radial-span/fit.json"):
        seen.update(json.loads(Path(file).read_text())["ids"])
    used={row["passage"] for row in source("train") if row["id"] in seen}
    dev={row["id"]:row for row in source("dev")}
    tydi={row["id"]:row for row in source("tydi")}
    for row in json.loads(Path("evidence/reading/squad.json").read_text())["rows"]:
        seen.add(row["id"])
        used.add(dev[row["id"]]["passage"])
    result={}
    for task in ("span","constrained","bounded"):
        for split,bank in (("squad" if task=="span" else "dev",dev),("tydi",tydi)):
            file=Path("evidence",task,split+".json")
            d=json.loads(file.read_text())
            key="summary"
            stats=d[key] if task=="constrained" else d[key]["arms"]
            arms=list(stats)
            ctrls={"span":["radial","global","independent"],"constrained":["base","free","fixed","lowrank"],"bounded":["base"]}[task]
            checks=0
            answers=[]
            titles=[]
            for row in d["rows"]:
                src=bank[row["id"]]
                assert row["title"]==src["title"] and row["id"] not in seen and src["passage"] not in used
                seen.add(row["id"]); used.add(src["passage"]); titles.append(src["title"])
                passage=src["passage"]
                score=[]
                offsets=tok(passage,add_special_tokens=False,return_offsets_mapping=True).offset_mapping if task=="span" else None
                for arm in arms:
                    body=row[arm]; text=body["text"]
                    if task=="span":
                        i=body["start"]; j=i+body["length"]-1
                        assert text==passage[offsets[i][0]:offsets[j][1]].strip()
                    else:
                        raw=tok.decode(body["tokens"])
                        assert body["stop"] in ("length","abstain","eos")
                        if task=="constrained" and arm!="free":
                            assert text=="" if body["stop"]=="abstain" else text==raw.strip() and text in passage
                        else:
                            assert raw==text
                    grade=marks(text,src["answers"])
                    np.testing.assert_allclose(grade,body["grade"],atol=1e-13,rtol=0)
                    score.append(grade)
                answers.append(score)
            arr=np.asarray(answers)
            names=list(dict.fromkeys(titles))
            index=np.array([names.index(t) for t in titles])
            draws=np.random.default_rng(1907).integers(len(names),size=(10000,len(names)))
            multiplicity=np.stack([np.bincount(row,minlength=len(names)) for row in draws])[:,index]
            model_totals=np.einsum('bn,nak->bak',multiplicity,arr)/multiplicity.sum(1)[:,None,None]
            for a,arm in enumerate(arms):
                reported=stats[arm]
                assert reported.get("exact",reported.get("exact_count"))==arr[:,a,0].sum()
                np.testing.assert_allclose(reported["f1"],arr[:,a,1].mean(),atol=1e-13,rtol=0)
                for ctrl in ctrls:
                    expected=reported["ci"] if task=="bounded" else reported.get("vs",reported.get("intervals"))[ctrl]
                    ci=np.quantile(model_totals[:,a]-model_totals[:,arms.index(ctrl)],[.025,.975],axis=0).T
                    np.testing.assert_allclose(ci,expected,atol=1e-12,rtol=0)
                    checks+=2
            result[str(file)]=dict(sha256=checksum(file),outputs=len(answers)*len(arms),paired_intervals=checks,
                                    unique_paragraphs=len(answers),titles=len(names))
    write(Path("evidence/reading/followup-recount.json"),result)
    print(result)

if __name__=="__main__":
    main()
