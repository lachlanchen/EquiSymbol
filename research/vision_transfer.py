"""Post-fit assessment on authenticated bilingual questions, seal photographs and articles."""
import fcntl
import gc
import gzip
import io
import json
import math
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
import torch
from PIL import Image

from radial.vision_chat import VisionChat, PROMOTED
from research.chat_assets import checksum
from research.evaluate_compact_reading import LANGS, HASHES, ROOT, FREE, prompt
from research.sweep import WIKI_PINS
from research.vision_book_round import EVIDENCE, ZIP
from research.vision_data import WORK, atom, digest
from research.vision_owner import PROJECT_LOCK
from research.vision_ink_calibration import calibration
from research.train_vision_chat import records,load_image


PUBLIC = Path("evidence/multimodal/transfer")


def rank(key):
    return digest(("equisymbol-book-transfer/"+key).encode())


def sources():
    reading=[]
    selection = json.loads(Path("evidence/compact-general/student-reading.json").read_text())["answers"]
    for lang, sha in zip(LANGS,HASHES):
        source = ROOT/(lang+".jsonl")
        if checksum(source)!=sha:
            raise ValueError("Belebele source changed")
        original={(r["link"],r["question_number"]):r for r in map(json.loads,source.read_text().splitlines())}
        for item in selection:
            if item["lang"]==lang:
                r=original[item["url"],item["number"]]
                if int(r["correct_answer_num"])-1 != item["gold"]:
                    raise ValueError("Belebele reference address changed")
                reading.append((lang,r))
    supplement = [json.loads(s) for s in (WORK/"book-delivery/supplement.jsonl").read_text().splitlines()]
    seen_groups={r["group"] for r in supplement}
    seen_images={Path(r["image"]).name for r in supplement if r.get("image")}
    seen_heads={r["answer"].split("。",1)[0] for r in supplement if r.get("image")}
    source=EVIDENCE/"fit.jsonl.gz"
    receipt=json.loads((EVIDENCE/"preparation.json").read_text())
    if checksum(source)!=receipt["files"][source.name]:
        raise ValueError("Original Kyoto roster changed")
    unique={}
    for r in sorted(map(json.loads,gzip.open(source,"rt")),key=lambda r:rank(r["group"])):
        if "seal/"+r["group"] not in seen_groups and r["source"] not in seen_images and r["head"] not in seen_heads:
            unique.setdefault(r["group"],r)
    seals=list(unique.values())[:32]
    wiki_file=Path(".local/wiki/validation-00000-of-00001.parquet")
    if checksum(wiki_file)!=WIKI_PINS["validation"]:
        raise ValueError("WikiText validation changed")
    articles={}
    title=None
    for row in pq.read_table(wiki_file,columns=["text"])["text"].to_pylist():
        if re.fullmatch(r" = [^=].*? = \n",row):
            title=row.strip()
        line=row.strip()
        if title and 350<=len(line)<=850 and "wiki/"+digest(title.encode()) not in seen_groups:
            cut=line.find(" ",len(line)//2)
            if cut>=0:
                articles.setdefault(title,("Continue this passage.\n"+line[:cut],line[cut:].strip()))
    chosen=[(title,*articles[title]) for title in sorted(articles,key=rank)[:32]]
    if [len(reading),len(seals),len(chosen)] != [128,32,32]:
        raise ValueError("Incomplete transfer roster")
    return reading,seals,chosen


@torch.inference_mode()
def assess(chat,cohorts):
    reading,seals,wiki=cohorts
    tokenizer=chat.processor.tokenizer
    codes=[tokenizer.encode(c,add_special_tokens=False) for c in "ABCD"]
    if any(len(seq)!=1 for seq in codes):
        raise ValueError("Use whole-token letters")
    letters=[seq[0] for seq in codes]
    answers=[]
    for lang,r in reading:
        picks=[]
        for reverse in (False,True):
            inputs=chat.inputs(prompt(r,reverse,lang))
            scores=chat.model(**inputs,logits_to_keep=1,use_cache=False).logits[0,-1,letters].float()
            picks.append(int(scores.argmax()))
        gold=int(r["correct_answer_num"])-1
        answers.append(dict(url=r["link"],number=r["question_number"],lang=lang,picks=picks,gold=gold,both=picks==[gold,3-gold]))
    museum=[]
    with ZipFile(ZIP) as z:
        for r in seals:
            b=z.read(r["member"])
            if digest(b)!=r["source"]:
                raise ValueError("Kyoto JPEG changed")
            with Image.open(io.BytesIO(b)) as image:
                response=chat.answer("请辨认这个小篆字，并给出《说文解字》的原文。",image.convert("RGB"),100)
            text=response["text"].strip()
            museum.append(dict(family=r["group"],source=r["source"],member=r["member"],head=r["head"],response=response,
                               reference_sha=digest((r["head"]+"。"+r["text"]).encode()),
                               head_hit=text.startswith(r["head"]+"。"),full_hit=text==r["head"]+"。"+r["text"]))
    passages=[]
    for article,question,answer in wiki:
        loss,tokens=chat.loss(question,None,answer)
        passages.append(dict(article=article,source=digest(question.encode()),answer=digest(answer.encode()),
                             bits_per_token=float(loss)/math.log(2),tokens=tokens))
    free=[dict(question=q,reply=chat.answer(q,None,120)) for q in FREE]
    return dict(reading=answers,seals=museum,wiki=passages,free=free)


def main():
    torch.set_num_threads(2)
    cohorts=sources()
    roster=dict(reading=[(l,r["link"],r["question_number"]) for l,r in cohorts[0]],
                seals=[r["source"] for r in cohorts[1]],wiki=[(title,digest(q.encode()),digest(a.encode())) for title,q,a in cohorts[2]])
    if sys.argv[1:]==["--reserve"]:
        atom(PUBLIC/"roster.json",roster)
        return
    if json.loads(json.dumps(roster)) != json.loads((PUBLIC/"roster.json").read_text()):
        raise ValueError("Transfer source selection changed")
    study=Path("evidence/multimodal")
    key=json.loads((study/"data.json").read_text())["train"]["sha256"]
    primary=json.loads((study/"rounds"/key/"result.json").read_text())
    first=WORK/"rounds"/key/"candidate.safetensors"
    if checksum(first)!=primary["candidate"]:
        raise ValueError("First trained adapter changed")
    versions={"original":None,"first_update":first,"serving":PROMOTED if PROMOTED.exists() else None}
    if any(not (study/"rounds"/checksum(p)/"result.json").is_file() for p in (WORK/"queue").glob("*.jsonl")):
        raise ValueError("Book update still pending")
    summary={}
    seen={}
    for name,path in versions.items():
        sha=checksum(path) if path else None
        if sha in seen:
            summary[name]=dict(summary[seen[sha]],same_as=seen[sha])
            continue
        out=PUBLIC/(name+".json")
        torch.manual_seed(20261211)
        chat=VisionChat("cuda",path)
        result=assess(chat,cohorts)
        result["ink"]=calibration(chat,records(WORK/"test.jsonl"),load_image)
        atom(out,result)
        seen[sha]=name
        summary[name]=dict(adapter=sha,record=checksum(out),
            both_orders={l:sum(r["both"] for r in result["reading"] if r["lang"]==l) for l in LANGS},
            seal_heads=sum(r["head_hit"] for r in result["seals"]),seal_entries=sum(r["full_hit"] for r in result["seals"]),
            wiki_mean_bits=sum(r["bits_per_token"] for r in result["wiki"])/len(result["wiki"]))
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    atom(PUBLIC/"result.json",dict(roster=checksum(PUBLIC/"roster.json"),
         protocol=checksum(Path("research/vision-transfer.md")),implementation=checksum(Path(__file__)),
         calibration=checksum(Path("research/vision_ink_calibration.py")),models=summary))


if __name__=="__main__":
    if sys.argv[1:]==["--reserve"]:
        main()
    else:
        with PROJECT_LOCK.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (PUBLIC/"result.json").exists():
                main()
