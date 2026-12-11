"""Count a uniquely identified original ARC option in a completed free answer."""
import argparse
import json
import gzip
import re
import unicodedata
from collections import Counter
from research.public_qa_data import OUT,WORK,data,sha,write
from research.public_qa_score import paired

def words(s):
    return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold()))

def choice(reply,options):
    labels,texts=options["label"],options["text"]
    rendered={k:words(v) for k,v in zip(labels,texts)}
    s=reply.strip()
    if s in labels:
        return s,"literal"
    exact=[k for k,v in rendered.items() if words(s)==v]
    if len(exact)==1:
        return exact[0],"complete_text"
    m=re.fullmatch(r"\(?([A-E1-5])\)?(?:\s*[:.、)\-]\s*|\s+)(.*)",s,re.I|re.S)
    if m and m[1].upper() in rendered:
        k=m[1].upper()
        if not words(m[2]) or words(m[2])==rendered[k]:
            return k,"label_and_option"
    return None,"unresolved"

def main(extra):
    original={r["id"]:r for r in data() if r["task"]=="arc"}
    f=json.loads((OUT/"freeze.json").read_bytes())
    archives={k:(OUT/(k+".jsonl.gz"),v) for k,v in f["answers"].items()}
    if extra:
        from research.dialogue_stage_data import OUT as EXTRA
        f2=json.loads((EXTRA/"freeze.json").read_bytes())
        archives["dialogue"]=(EXTRA/"dialogue.jsonl.gz",f2["archives"]["dialogue"])
    result={}; hits={}; details={}
    for k,(p,digest) in archives.items():
        assert sha(p)==digest
        rows=[r for r in map(json.loads,gzip.decompress(p.read_bytes()).splitlines()) if r["task"]=="arc"]
        details[k]=[]
        for r in rows:
            source=original[r["id"]]
            c,method=choice(r["reply"],source["options"])
            correct=c in source["gold"] and r["stop"]=="eos"
            details[k].append(dict(id=r["id"],selected=c,reason=method,hit=correct))
        hits[k]=[r["hit"] for r in details[k]]
        result[k]=dict(n=len(rows),correct=sum(hits[k]),recognized=sum(r["selected"] is not None for r in details[k]),
                       counts=Counter(r["reason"] for r in details[k]))
    for k in result:
        result[k]["vs_stock"]=paired(hits[k],hits["stock"])
    out=EXTRA if extra else OUT
    write(out/"arc-content.json",dict(posthoc=True,arms=result,records=details))
    print({k:r["correct"] for k,r in result.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dialogue",action="store_true");main(p.parse_args().dialogue)
