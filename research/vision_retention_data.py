"""Source-ordered bilingual retention questions, kept outside training and serving."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from research.vision_paths import ilm_root
from research.vision_data import atom

PUBLIC=Path("evidence/multimodal/retention")
# Larger unit, smaller unit and exact ratio.
PAIRS=[
    ("kilograms","千克","grams","克",1000), ("grams","克","milligrams","毫克",1000),
    ("litres","升","millilitres","毫升",1000), ("metres","米","centimetres","厘米",100),
    ("centimetres","厘米","millimetres","毫米",10), ("metres","米","millimetres","毫米",1000),
    ("hours","小时","minutes","分钟",60), ("minutes","分钟","seconds","秒",60),
    ("days","天","hours","小时",24), ("weeks","周","days","天",7),
    ("seconds","秒","milliseconds","毫秒",1000), ("kilowatts","千瓦","watts","瓦",1000),
    ("megawatts","兆瓦","kilowatts","千瓦",1000), ("kilojoules","千焦","joules","焦耳",1000),
    ("kilohertz","千赫","hertz","赫兹",1000), ("kilopascals","千帕","pascals","帕",1000),
]


def rank(value):
    return hashlib.sha256(("equisymbol-retention-v1/"+value).encode()).hexdigest()


def panel():
    out=[]
    files={}
    for i,(en1,zh1,en2,zh2,factor) in enumerate(sorted(PAIRS,key=lambda r:rank(r[0]+"/"+r[2]))):
        family=en1+"/"+en2
        for j, n in enumerate((3+i%4,7+i%5)):
            amount,target=(n,n*factor) if not j else (n*factor,n)
            a,b,c,d=(en1,en2,zh1,zh2) if not j else (en2,en1,zh2,zh1)
            for lang, text in (("en",f"Convert {amount} {a} to {b}. Give the number only."),
                               ("zh",f"{amount}{c}等于多少{d}？请只写阿拉伯数字。")):
                out.append(dict(id=family+f"/{j}",family=family,task="conversion",lang=lang,
                                split="test" if i%2 else "dev",prompt=text,answers=[str(target)]))
    langs={}
    for lang in ("en","zh"):
        path=ilm_root()/"data/raw/xquad"/("xquad."+lang+".json")
        blob=path.read_bytes()
        files[lang]=hashlib.sha256(blob).hexdigest()
        data=json.loads(blob)
        langs[lang]={}
        for article in data["data"]:
            for para in article["paragraphs"]:
                for q in para["qas"]:
                    if all(para["context"][a["answer_start"]:a["answer_start"]+len(a["text"])]==a["text"] for a in q["answers"]):
                        langs[lang][q["id"]]=(article["title"],para["context"],q)
    articles={}
    for key in sorted(langs["en"].keys() & langs["zh"].keys(),key=rank):
        name=langs["en"][key][0]
        articles.setdefault(name,key)
    if len(articles)!=48:
        raise ValueError("The original 48 articles could not be recovered")
    for i,title in enumerate(sorted(articles,key=rank)):
        key=articles[title]
        for lang in ("en","zh"):
            _,passage,q=langs[lang][key]
            instruction="Answer with the shortest exact span from the passage." if lang=="en" else "请直接引用文中最短的答案。"
            out.append(dict(id=key,family=title,task="xquad",lang=lang,split="test" if i%2 else "dev",
                prompt=passage+"\n\n"+q["question"]+"\n"+instruction, answers=[a["text"] for a in q["answers"]]))
    return out,files


def reservation(rows,files):
    return dict(files=files,protocol=hashlib.sha256(Path("research/vision-retention.md").read_bytes()).hexdigest(),
        rows=[dict(**{k:r[k] for k in ("id","family","task","lang","split")},prompt=rank(r["prompt"]),
                   target=rank(json.dumps(r["answers"],ensure_ascii=False))) for r in rows])


def numeric(text,answers):
    s=unicodedata.normalize("NFKC",text).strip().removesuffix("。").strip()
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?",s):
        return False
    return Decimal(s.replace(",",""))==Decimal(answers[0])


def comparison(text,answers,lang):
    pattern=r"[a-z0-9]+" if lang=="en" else r"[\u3400-\u9fff]|[a-z0-9]+"
    def units(s):
        return re.findall(pattern,unicodedata.normalize("NFKC",s).lower())
    u=units(text)
    best=(0.,0)
    for answer in answers:
        v=units(answer)
        if not v:
            continue
        hit=(Counter(u)&Counter(v)).total()
        best=max(best,(2*hit/(len(u)+len(v)),int(u==v)))
    return best


if __name__=="__main__":
    rows,files=panel()
    atom(PUBLIC/"roster.json",reservation(rows,files))
    print(Counter((r["task"],r["split"]) for r in rows))
