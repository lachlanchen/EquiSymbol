"""Independently reconstruct the four QA scores and two paired-language results."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import re
import string

import numpy as np
from transformers import AutoTokenizer

from research.chat_assets import CHECKPOINT,checksum
from research.reading_data import roster,twins
from research.sweep import write

ROOT=Path("evidence/reading")
MODES=("radial","fixed","lowrank","base")


def tokens(text):
    stripped=re.sub("["+re.escape(string.punctuation)+"]","",text.lower())
    return [word for word in stripped.split() if word not in ("a","an","the")]


def run():
    enc=AutoTokenizer.from_pretrained(CHECKPOINT,local_files_only=True)
    train=roster(enc,"train")
    held=roster(enc,"dev")
    for key in ("id","title","passage"):
        if set(r[key] for r in train)&set(r[key] for r in held):raise ValueError(key)
    synth=twins()
    fit=Path("models/passage-reader/fit.json")
    stats=dict(fit=checksum(fit),train_titles=len(set(r["title"] for r in train)),panels={})
    assert json.loads(fit.read_text())["ids"]==[r["id"] for r in train]
    for dataset,rows in (("squad",held),("english",synth[:64]),("chinese",synth[64:])):
        path=ROOT/(dataset+".json")
        raw=json.loads(path.read_text())
        assert raw["fit_sha"]==checksum(fit) and len(raw["rows"])==len(rows)
        decisions=defaultdict(list)
        for row,pred in zip(rows,raw["rows"]):
            assert pred["id"]==row["id"]
            for mode in MODES:
                output=pred[mode]
                decoded=enc.decode(output["tokens"],skip_special_tokens=True)
                assert decoded==output["text"]
                ts=tokens(decoded)
                exact, f1=0,0.
                for answer in row["answers"]:
                    ref=tokens(answer)
                    k=sum(min(ts.count(t),ref.count(t)) for t in set(ts))
                    exact=max(exact,int(ts==ref))
                    f1=max(f1,2*k/(len(ts)+len(ref)) if ts or ref else 1.)
                np.testing.assert_allclose([exact,f1],output["grade"],rtol=0,atol=1e-14)
                decisions[mode].append((exact,f1))
        res=dict(file=checksum(path),cases=len(rows),arms={})
        for mode,grades in decisions.items():
            exact=sum(i for i,_ in grades)
            f1=math.fsum(s for _,s in grades)/len(rows)
            expected=raw["summary"]["arms"][mode]
            assert math.isclose(exact/len(rows),expected["exact"],abs_tol=1e-14) and math.isclose(f1,expected["f1"],abs_tol=1e-14)
            res["arms"][mode]=dict(exact_count=exact,mean_f1=f1)
            if dataset!="squad":
                both=sum(grades[i][0]*grades[i+1][0] for i in range(0,len(rows),2))
                assert both==expected["both"]
                res["arms"][mode]["both"]=both
        stats["panels"][dataset]=res
    write(ROOT/"audit.json",stats)
    print(json.dumps(stats,indent=2))


if __name__=="__main__":run()
