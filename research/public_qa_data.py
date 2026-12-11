"""Reserve external zero-shot questions and check local fine-tuning source overlap."""
import csv
import hashlib
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq
from rapidfuzz import fuzz

WORK = Path(".local/public-qa-v1")
OUT = Path("evidence/public-qa-v1")
RAW = WORK / "raw"
TRAIN = Path(".local/multimodal")
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FILES = {
    "xquad.zh.json": "691d0b3359bc6b8faa8de931dfdfe21d50a65861ae348e32a0d1a0190b0c8835",
    "xquad.en.json": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
    "mgsm_zh.tsv": "b2fa63151022370a0de1f4211c8c284eae74b0f5a3b003b1d5982c0d4a73f661",
    "mgsm_en.tsv": "50021d0f28cc957edcb44e7806425b1c7fbd648ddcb9e0a8ec689d10e57d40fa",
    "arc.parquet": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
}

def sha(path):
    with Path(path).open("rb") as file:
        h = hashlib.sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)

def rank(key):
    return hashlib.sha256(("external-general-qa/v1/" + key).encode()).hexdigest()

def norm(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())

def page(text):
    font = ImageFont.truetype(str(FONT), 25, index=2)
    lines, line, width = [], "", 0
    for c in text:
        advance = font.getlength(c)
        if c == "\n" or width + advance > 816:
            lines.append(line)
            line, width = "", 0
        if c != "\n":
            line += c
            width += advance
    lines.append(line)
    im = Image.new("RGB", (864, 40 + len(lines) * 38), "white")
    draw = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        draw.text((24, 14 + 38*i), line, fill="black", font=font)
    return im

def data():
    assert all(sha(RAW/k) == v for k,v in FILES.items())
    rows = []
    def passages(lang):
        return {q["id"]: (p["context"], q) for d in json.loads((RAW/f"xquad.{lang}.json").read_bytes())["data"]
                for p in d["paragraphs"] for q in p["qas"]}
    zh, en = passages("zh"), passages("en")
    selected = set()
    for key in sorted(zh, key=rank):
        passage, question = zh[key]
        if passage in selected:
            continue
        selected.add(passage)
        eq, reference = en[key]
        rows.append(dict(id="xquad/"+key, task="xquad", question=question["question"], passage=passage,
                         aliases=[reference["question"], eq], gold=[a["text"] for a in question["answers"]]))
    def mathrows(lang):
        with (RAW/f"mgsm_{lang}.tsv").open() as f:
            return list(csv.reader(f, delimiter="\t"))
    for i, (z,e) in enumerate(zip(mathrows("zh"), mathrows("en"), strict=True)):
        assert z[1].strip() == e[1].strip()
        rows.append(dict(id=f"mgsm/{i}",task="mgsm",question=z[0],aliases=[e[0]],gold=[z[1].strip()]))
    for x in pq.read_table(RAW/"arc.parquet").to_pylist():
        rows.append(dict(id="arc/"+x["id"],task="arc",question=x["question"],options=x["choices"],gold=[x["answerKey"]]))
    return rows

def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from strings(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from strings(item)

def screen(rows):
    sys.path.insert(0,str(WORK/"deps"))
    import ahocorasick
    patterns = defaultdict(set)
    for row in rows:
        for s in [row["question"], row.get("passage",""), *row.get("aliases",[])]:
            n = norm(s)
            if n:
                size = min(14,len(n))
                for i in {int(k*(len(n)-size)/4) for k in range(5)}:
                    patterns[n[i:i+size]].add((row["id"],n))
    machine = ahocorasick.Automaton()
    for s, records in patterns.items():
        machine.add_word(s, records)
    machine.make_automaton()
    matched, counts, sources = {}, Counter(), {}
    def check(record, origin):
        counts[origin] += 1
        for field in strings(record):
            n = norm(field)
            if len(n) < 5:
                continue
            candidates = set()
            for _, found in machine.iter(n):
                candidates.update(found)
            for key,s in candidates:
                if key in matched or len(n) < .9*len(s):
                    continue
                if s in n or (len(s)>=18 and fuzz.partial_ratio(s,n,score_cutoff=92)>=92):
                    matched[key] = [origin,counts[origin], "contained" if s in n else "near"]
    dbfile = TRAIN/"long-vision-v1/sources.sqlite3"
    sources[str(dbfile)] = sha(dbfile)
    with sqlite3.connect(f"file:{dbfile}?mode=ro",uri=True) as db:
        for domain, payload in db.execute("select domain,payload from samples"):
            check(json.loads(payload),domain)
    files = [TRAIN/"train.jsonl", *sorted(TRAIN.glob("**/train.json")), *sorted((TRAIN/"queue").glob("*.jsonl"))]
    for p in files:
        sources[str(p)] = sha(p)
        if p.suffix == ".jsonl":
            with p.open() as f:
                for s in f:
                    if s.strip():
                        check(json.loads(s),str(p))
        else:
            for x in json.loads(p.read_bytes()):
                check(x,str(p))
    # Original English SQuAD training split, including prior project work.
    p = Path(".local/squad/train-v1.1.json")
    sources[str(p)] = sha(p)
    for d in json.loads(p.read_bytes())["data"]:
        for para in d["paragraphs"]:
            check(para,str(p))
    return dict(matches=matched, records=counts, files=sources)

def materialize_inputs(rows, audit):
    prompts, answers = [], {}
    for task,limit in [("mgsm",100),("arc",120),("xquad",120)]:
        pool=sorted((r for r in rows if r["task"]==task and r["id"] not in audit["matches"]),key=lambda r:rank(r["id"]))
        assert len(pool)>=limit
        for i,row in enumerate(pool[:limit]):
            key,question=row["id"],row["question"]
            answers[key]=row["gold"]
            if task=="mgsm":
                prompt=question+"\n请简要列出计算过程，最后一行只写最终数值。"
            elif task=="arc":
                options=row["options"]
                prompt=question+"\n"+"\n".join(f"{k}. {v}" for k,v in zip(options["label"],options["text"]))+"\nAnswer with the choice label alone."
            else:
                suffix="\n问题："+question+"\n请仅用原文中最短的连续片段回答。"
                prompt=row["passage"]+suffix
                if i<40:
                    path=WORK/"images"/(key.split("/")[1]+".png")
                    path.parent.mkdir(parents=True,exist_ok=True)
                    page(row["passage"]).save(path)
                    prompts.append(dict(id=key+"/image",task="xquad_image",prompt=suffix.strip(),image=str(path),image_sha=sha(path)))
                    answers[key+"/image"]=row["gold"]
            prompts.append(dict(id=key,task=task,prompt=prompt))
    write(WORK/"inputs.json",prompts)
    write(WORK/"references.json",answers)
    return prompts


def main():
    rows=data()
    audit=screen(rows)
    write(OUT/"overlap.json",audit)
    prompts=materialize_inputs(rows, audit)
    write(OUT/"reservation.json",dict(source_files=FILES,font=sha(FONT),inputs=sha(WORK/"inputs.json"),references=sha(WORK/"references.json"),
          overlap=sha(OUT/"overlap.json"),ids=[r["id"] for r in prompts],counts=Counter(r["task"] for r in prompts),
          valid_screen_pool=Counter(r["task"] for r in rows if r["id"] not in audit["matches"])))
if __name__=="__main__":
    main()
