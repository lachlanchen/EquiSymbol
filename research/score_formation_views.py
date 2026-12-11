"""Deterministic, edition-bound scoring of frozen free responses."""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.chat_assets import checksum
from research.formation_views import DATA, FAMILY, LABELS, REPORT
from research.historical_bilingual import FOLDER, normalized, read
from research.vision_data import atom


def role(text, char, semantic):
    char=re.escape(FAMILY(char))
    name=r"(?:表义|表意|形旁|意符|义符|形符|义旁)" if semantic else r"(?:表音|表声|声旁|声符|音符|音旁)"
    return bool(re.search(char+r"(?:部|旁)?(?:是|为|作为|用作|用来)?"+name,text) or
                re.search(name+r"(?:是|为|用|[:：])?"+char,text))


def grade(row, reply):
    text=FAMILY(re.sub(r"[\s「」『』“”\"《》*]", "",reply["text"]))
    if row["kind"]=="compound":
        s,p=row["semantic"],row["phonetic"]
        clause=lambda a,b: "从"+FAMILY(a)+FAMILY(b)+"声" in text.replace("，","").replace("、","")
        right=(role(text,s,True) and role(text,p,False)) or clause(s,p)
        reverse=(role(text,p,True) and role(text,s,False)) or clause(p,s)
        formation=right and not reverse
    else:
        reverse=False
        formation=FAMILY(row["shape"]) in text
    listed={label for label in LABELS if FAMILY(label) in text}
    stages=listed==set(row["labels"])
    missing=bool(re.search(r"(?:没有|未见|未给|未载|未提供|未显示|缺少|无法|不能|不足|未收录)",text))
    specific=bool(re.search(r"[^谁]表义|[^谁]表音|从.?.声|象.{1,16}形",text))
    return dict(formation=bool(formation),stages=stages,joint=bool(formation and stages),
                reverse=bool(reverse),abstains=missing and not specific,eos=reply["stop"]=="eos")


def score():
    fit=read(REPORT/"fit.json")
    cases=read(DATA/"test.json")
    bank={r["head"]:r for r in cases}
    old={r["head"]:r for r in read(FOLDER/"rows.json") if r["split"]=="test"}
    grades=[]
    totals={}
    old_grades=[]
    for arm in ("general","bilingual","candidate"):
        rows=read(REPORT/(arm+".json"))
        seen=set()
        split=defaultdict(list)
        for reply in rows:
            key=(reply["head"],reply["view"])
            if key in seen:
                raise ValueError("Duplicate record")
            seen.add(key)
            if reply["view"]=="bilingual":
                row=old[reply["head"]]
                text=normalized(reply["text"])
                en=any(re.search(r"(?<![a-z])"+re.escape(normalized(word))+r"(?![a-z])",text)
                       for word in re.split("[;,]",row["english"]) if word.strip())
                zh=normalized(row["chinese"]) in text
                old_grades.append(dict(head=reply["head"],english=en,chinese=zh,joint=en and zh))
                continue
            row=bank[reply["head"]]
            g=grade(row,reply)
            grades.append(dict(arm=arm,head=row["head"],view=reply["view"],**g))
            split[reply["view"]].append(g)
        if set(split)!={"full","missing","exchanged"} or any(len(v)!=len(cases) for v in split.values()):
            raise ValueError("Incomplete held cohort")
        totals[arm]={view:{k:sum(g[k] for g in v) for k in v[0]} for view,v in split.items()}
    if len(old_grades)!=24:
        raise ValueError("Missing bilingual evaluation")
    retention={k:sum(g[k] for g in old_grades) for k in ("english","chinese","joint")}
    candidate=totals["candidate"]
    n=len(cases)
    wins=candidate["full"]["joint"]
    accepted=(wins>=4+max(totals[k]["full"]["joint"] for k in ("bilingual","general"))
              and wins>candidate["exchanged"]["joint"] and candidate["missing"]["abstains"]*2>=n)
    index={(r["arm"],r["view"],r["head"]):r for r in grades}
    comparisons={}
    for arm in ("general","bilingual"):
        d=np.array([int(index["candidate","full",r["head"]]["joint"])-int(index[arm,"full",r["head"]]["joint"]) for r in cases])
        rng=np.random.default_rng(61211)
        qs=np.quantile(rng.choice(d,(10000,n)).mean(axis=1),[.025,.975])
        comparisons[arm]=dict(gained=int(sum(d>0)),lost=int(sum(d<0)),difference=float(d.mean()),interval=qs.tolist())
    atom(REPORT/"results.json",dict(n=n,totals=totals,retention=retention,paired=comparisons,
        specialist_qualified=accepted,retention_passed=retention["joint"]>=9 and retention["english"]>=21,
        output_hashes={a:checksum(REPORT/(a+".json")) for a in totals},weights=fit["weights"],
        expected=[{k:v for k,v in r.items() if k not in ("full","missing")} for r in cases],
        grades=grades,retention_rows=old_grades))
    print(totals,retention,comparisons,accepted,flush=True)


if __name__=="__main__":
    score()
