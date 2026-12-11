"""Prepare bilingual reading questions and screen held article pairs against earlier sources."""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from tokenizers import Tokenizer

from research.public_qa_data import WORK as PRIOR, norm, sha, write
from research.vision_paths import ilm_root, raw_root

RUN = Path(".local/native-glyph-v1")
WORK = RUN / "source-copy"
PUBLIC = Path("evidence/native-glyph-v1/source-copy")
DB = Path(".local/multimodal/long-vision-v1/sources.sqlite3")
TOKENIZER = Path("models/native-glyph/tokenizer.json")


def read(path):
    return json.loads(path.read_bytes())


def rank(text):
    return hashlib.sha256(("native-source-reading-v1/" + text).encode()).hexdigest()


def source_file(lang, split):
    if lang == "en":
        name = "train" if split=="train" else "dev"
        return Path(f".local/squad/{name}-v1.1.json")
    return raw_root()/f"cmrc2018/cmrc2018_{split}.json"


def reading_request(passage, question, lang):
    instruction = "Answer briefly using the passage." if lang=="en" else "请根据原文简短回答。"
    return passage + "\n" + question + "\n" + instruction


def user_prefix(tok, prompt):
    return [1] + tok.encode("user\n"+prompt, add_special_tokens=False).ids + [2,1] + tok.encode("assistant\n",add_special_tokens=False).ids


def distinct_answers(q1, q2):
    a,b = ([norm(s) for s in q["answers"]] for q in (q1,q2))
    return all(x and y and x not in y and y not in x for x in a for y in b)


def questions(paragraph, lang, tok):
    passage = paragraph["context"]
    result = []
    for q in paragraph["qas"]:
        answers = list(dict.fromkeys(a["text"].strip() for a in q["answers"]
                       if a["text"].strip() and a["text"].strip() in passage))
        if not answers:
            continue
        prefix = user_prefix(tok, reading_request(passage,q["question"],lang))
        target = tok.encode((" " if lang=="en" else "") + answers[0],add_special_tokens=False).ids + [2]
        if len(prefix) + len(target)>448 or len(target)>48:
            continue
        result.append((dict(id=lang+"/"+q["id"], question=q["question"], answers=answers), prefix, target))
    return result


def candidates(lang, docs, xquad, tok):
    pool = []
    for doc in docs:
        article=doc["title"]
        for para in doc["paragraphs"]:
            if norm(para["context"]) in xquad:
                continue
            qs=sorted((q for q,_,_ in questions(para,lang,tok) if norm(q["question"]) not in xquad),
                      key=lambda q:rank(q["id"]))
            pair=next(((x,y) for x,y in combinations(qs,2) if distinct_answers(x,y)),None)
            if pair:
                key=rank(lang+"/"+article+"/"+para["context"])
                pool.append(dict(key=key,lang=lang,article=article,passage=para["context"],questions=pair))
    return sorted(pool,key=lambda row:row["key"])


def screen(pool, tok):
    sys.path.insert(0,str(PRIOR/"deps"))
    import ahocorasick
    machine=ahocorasick.Automaton()
    patterns=defaultdict(set)
    for r in pool:
        for s in [r["passage"],*(q["question"] for q in r["questions"])]:
            patterns[norm(s)].add(r["key"])
    for s,keys in patterns.items():
        machine.add_word(s,list(keys))
    machine.make_automaton()
    matched=defaultdict(set)
    count=Counter()
    def check(text,source):
        count[source]+=1
        for _,keys in machine.iter(norm(text)):
            matched[source].update(keys)
    manifest=read(ilm_root()/"artifacts/e66b_like_text/B/manifest.json")
    path=Path.home()/".cache/huggingface/hub/datasets--jingyaogong--minimind_dataset/blobs"/manifest["file_sha256"]
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            t=json.loads(line)["text"]
            if int(hashlib.sha256(t.encode()).hexdigest()[:8],16)%100:
                check(t,"pretraining")
    if digest.hexdigest()!=manifest["file_sha256"] or count["pretraining"]!=manifest["training_lines"]:
        raise ValueError("Pretraining stream differs")
    if sha(DB)!=read(Path("evidence/native-glyph-v1/sources.json"))["database"]:
        raise ValueError("Earlier supervised store differs")
    with sqlite3.connect(f"file:{DB}?mode=ro&immutable=1",uri=True) as db:
        for (payload,) in db.execute("select payload from samples"):
            r=json.loads(payload)
            check("\n".join(v for v in r.values() if isinstance(v,str)),"base_supervision")
    for r in read(PRIOR/"character-clause-reading/train.json"):
        check(r["prompt"]+"\n"+r["answer"],"paired_pages")
    f=RUN/"dialogue"
    if any(sha(f/name)!=ref for name,ref in read(Path("evidence/native-glyph-v1/dialogue-data.json"))["files"].items() if name.startswith("train")):
        raise ValueError("Human dialogue training changed")
    data=np.memmap(f/"train.u16",mode="r",dtype="<u2")
    for off,p,n,*_ in read(f/"train.json"):
        check(tok.decode(data[off:off+p+n].tolist(),skip_special_tokens=False),"human_training")
    return set().union(*matched.values()),dict(count),{k:len(v) for k,v in matched.items()}


def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(TOKENIZER))
    dev={l:read(source_file(l,"dev"))["data"] for l in ("en","zh")}
    blocked=set()
    xquad=set()
    for lang,code in (("en","en"),("zh","zh")):
        for d in read(PRIOR/f"raw/xquad.{code}.json")["data"]:
            for p in d["paragraphs"]:
                xquad.add(norm(p["context"]))
                xquad.update(norm(q["question"]) for q in p["qas"])
        for d in dev[lang]:
            for p in d["paragraphs"]:
                blocked.add(norm(p["context"]))
                blocked.update(norm(q["question"]) for q in p["qas"])
    blocked.update(xquad)
    pool=[r for lang in dev for r in candidates(lang,dev[lang],xquad,tok)]
    excluded,counts,hits=screen(pool,tok)
    held=[]
    for lang in dev:
        articles=set()
        for r in pool:
            if r["lang"]!=lang or r["key"] in excluded or r["article"] in articles:
                continue
            held.append(r)
            articles.add(r["article"])
            if len(articles)==32:
                break
    # Every enrolled article has a length-near donor with neither original answer.
    for lang in dev:
        instances=[r for r in held if r["lang"]==lang]
        for r in instances:
            gold=[norm(a) for q in r["questions"] for a in q["answers"]]
            options=[s for s in instances if s["key"]!=r["key"] and all(a not in norm(s["passage"]) for a in gold)]
            if not options:
                r["donor"]=None
                continue
            r["donor"]=min(options,key=lambda s:(abs(len(s["passage"])-len(r["passage"])),s["key"]))["key"]
    write(WORK/"held.json",held)
    index=[]
    with (WORK/"train.u16").open("wb") as f:
        for lang in dev:
            dev_articles={norm(d["title"]) for d in dev[lang]}
            for doc in read(source_file(lang,"train"))["data"]:
                if norm(doc["title"]) in dev_articles:
                    continue
                for para in doc["paragraphs"]:
                    if norm(para["context"]) in blocked:
                        continue
                    for q,prefix,target in questions(para,lang,tok):
                        if norm(q["question"]) in blocked:
                            continue
                        offset=f.tell()//2
                        np.asarray(prefix+target,dtype="<u2").tofile(f)
                        index.append([offset,len(prefix),len(target),lang])
    write(WORK/"train.json",index)
    enrolled=[dict(article=r["article"],key=r["key"],lang=r["lang"],donor=r["donor"],
                    questions=[q["id"] for q in r["questions"]]) for r in held]
    write(PUBLIC/"data.json",dict(train=dict(Counter(r[-1] for r in index)),held=dict(Counter(r["lang"] for r in held)),
        cases=enrolled,eligible=len(pool),screened_rows=counts,source_matches=hits,remaining=len(pool)-len(excluded),
        inputs={f"{lang}/{split}":sha(source_file(lang,split)) for lang in dev for split in ("train","dev")},
        files={name:sha(WORK/name) for name in ("train.u16","train.json","held.json")},protocol=sha(PUBLIC/"protocol.md")))
    print("Reading sources",len(index),"training questions;",len(held),"held article pairs",flush=True)


if __name__=="__main__":
    prepare()
