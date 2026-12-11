"""Score a jointly frozen four-model panel and retain paired uncertainty."""
import gzip
import json
import re
import string
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from research.public_qa_data import OUT, WORK, sha, write

def normalized(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",s).split())

def c_tokens(s):
    return re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", unicodedata.normalize("NFKC",s).casefold())

def f1(a,b):
    a,b=c_tokens(a),c_tokens(b)
    common=sum((Counter(a)&Counter(b)).values())
    return 2*common/(len(a)+len(b)) if a and b else float(a==b)

def grade(r,refs):
    s = r["reply"].strip()
    ended = r["stop"]=="eos"
    if r["task"]=="arc":
        literal=unicodedata.normalize("NFKC",s).upper()
        return dict(hit=ended and literal in refs)
    if r["task"]=="mgsm":
        last=unicodedata.normalize("NFKC",s.splitlines()[-1]).strip() if s else ""
        number=r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
        valid=re.fullmatch(number,last)
        gold=Decimal(refs[0].replace(",",""))
        seq=re.findall(number,s)
        return dict(hit=bool(ended and valid and Decimal(last.replace(",",""))==gold),
            last_number_correct=bool(ended and seq and Decimal(seq[-1].replace(",",""))==gold))
    return dict(hit=ended and any(normalized(s)==normalized(t) for t in refs),character_f1=max(f1(s,t) for t in refs) if ended else 0.)

def paired(a,b):
    d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    rng=np.random.default_rng(20261211)
    boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
    return dict(gains=int((d>0).sum()),losses=int((d<0).sum()),mean=float(d.mean()),
                ci95=np.quantile(boot,[.025,.975]).tolist())

def main():
    frozen=json.loads((OUT/"freeze.json").read_bytes())
    pin=json.loads((OUT/"checkpoints.json").read_bytes())
    assert sha(OUT/"checkpoints.json")==frozen["checkpoints"] and sha(OUT/"reservation.json")==pin["reservation"]
    roster=json.loads((OUT/"reservation.json").read_bytes())
    ids=roster["ids"]
    outputs={}
    for k,v in frozen["answers"].items():
        p=OUT/(k+".jsonl.gz")
        assert sha(p)==v
        records=list(map(json.loads,gzip.decompress(p.read_bytes()).splitlines()))
        assert [r["id"] for r in records]==ids
        outputs[k]={r["id"]:r for r in records}
    assert set(outputs)=={"stock","release3000","trained5760","half5760"}
    assert sha(WORK/"references.json")==roster["references"]
    refs=json.loads((WORK/"references.json").read_bytes())
    assert set(ids)==refs.keys()
    rows={k:{i:grade(r,refs[i]) for i,r in records.items()} for k,records in outputs.items()}
    result={}
    for task in roster["counts"]:
        subset=[i for i in ids if outputs["stock"][i]["task"]==task]
        arms={}
        for k in outputs:
            a=[rows[k][i]["hit"] for i in subset]
            arms[k]=dict(n=len(a),correct=sum(a),caps=sum(outputs[k][i]["stop"]=="cap" for i in subset))
            for field in ("character_f1","last_number_correct"):
                if field in rows[k][subset[0]]:
                    arms[k][field]=sum(rows[k][i][field] for i in subset)/len(a)
            arms[k]["comparisons"]={other:paired(a,[rows[other][i]["hit"] for i in subset]) for other in outputs if other!=k}
        result[task]=arms
    pictures=[i for i in ids if i.endswith("/image")]
    modality={k:paired([rows[k][i]["hit"] for i in pictures],[rows[k][i[:-6]]["hit"] for i in pictures]) for k in outputs}
    write(OUT/"scores.json",dict(freeze=sha(OUT/"freeze.json"),tasks=result,image_minus_text=modality,
          transitions={t:{kind:next((i for i in ids if outputs["stock"][i]["task"]==t and
             rows["half5760"][i]["hit"]==want and rows["release3000"][i]["hit"]!=want),None)
             for kind,want in [("gain",True),("loss",False)]} for t in result}))
    flat=[dict(id=i,grades={k:rows[k][i] for k in outputs}) for i in ids]
    (OUT/"grades.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r)+"\n" for r in flat).encode(),mtime=0))
    for t,arms in result.items():
        print(t,{k:(a["correct"],a["n"],a["caps"]) for k,a in arms.items()})
if __name__=="__main__":
    main()
