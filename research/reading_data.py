"""Source selection and SQuAD's normalized token scoring."""
from collections import Counter
import hashlib
import json
import random
import re
import string

from research.chat_assets import DATA,checksum
PINS={"train":"3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955","dev":"95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"}


def roster(tok,split):
    path=DATA/(split+"-v1.1.json")
    if checksum(path)!=PINS[split]:raise ValueError(path)
    rows=[]
    for article in json.loads(path.read_bytes())["data"]:
        for paragraph in article["paragraphs"]:
            context=paragraph["context"]
            for qa in paragraph["qas"]:
                rows.append((qa["id"],article["title"],context,qa))
    ordered=sorted(rows,key=lambda row:hashlib.sha256(row[0].encode()).digest())
    contexts=set()
    counts=Counter()
    result=[]
    for id_,title,passage,qa in ordered:
        if passage in contexts or (split=="dev" and counts[title]>=4):continue
        if len(tok.encode(passage,add_special_tokens=False))>256 or len(tok.encode(qa["question"],add_special_tokens=False))>64:continue
        answers=[a["text"] for a in qa["answers"]]
        if split=="train" and len(tok.encode(answers[0],add_special_tokens=False))>16:continue
        result.append(dict(id=id_,title=title,passage=passage,question=qa["question"],answers=answers))
        contexts.add(passage)
        counts[title]+=1
        if len(result)==(1024 if split=="train" else 128):break
    return result


def twins():
    rng=random.Random(9173)
    rows=[]
    for language in ("en","zh"):
        for i in range(32):
            codes=["".join(rng.choices("BCDFGHJKLMNPRSTVWXYZ",k=4))+str(rng.randrange(100,1000)) for _ in range(2)]
            for side in (0,1):
                a,b=(codes if side==0 else codes[::-1])
                if language=="en":
                    passage=f"At the archive, Mina received badge {a}. Leo received badge {b}."
                    question="What badge did Mina receive?"
                else:
                    passage=f"登记表记载，小林领到的编号是{a}，小周领到的编号是{b}。"
                    question="小林领到的编号是什么？"
                rows.append(dict(id=f"{language}-{i}-{side}",title=f"{language}-{i}",passage=passage,
                                 question=question,answers=[a]))
    return rows


def normalized(text):
    text="".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b"," ",text).split()


def grade(text,answers):
    u=normalized(text)
    exact,f1=0.,0.
    for answer in answers:
        v=normalized(answer)
        overlap=sum((Counter(v)&Counter(u)).values())
        exact=max(exact,float(v==u))
        f1=max(f1,2*overlap/(len(v)+len(u)) if v or u else 1.)
    return exact,f1
