import hashlib
import json
from collections import Counter
import pyarrow.parquet as pq
from radial.span import WIDTH
from research.chat_assets import DATA,checksum,fetch
from research.reading_data import PINS,roster

TYDI="38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d"
URL="https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/da78f23f9119363459acbaf46bf89426ff26c259/secondary_task/validation-00000-of-00001.parquet"


def source(split):
    if split=="tydi":
        path=DATA/"tydi-dev.parquet"
        fetch(URL,path,TYDI)
        for row in pq.read_table(path).to_pylist():
            if row["id"].startswith("english-"):
                yield dict(id=row["id"],title=row["title"],passage=row["context"],question=row["question"],
                           answers=row["answers"]["text"],offset=row["answers"]["answer_start"][0])
    else:
        path=DATA/(split+"-v1.1.json")
        if checksum(path)!=PINS[split]:raise ValueError(path)
        for article in json.loads(path.read_bytes())["data"]:
            for paragraph in article["paragraphs"]:
                for q in paragraph["qas"]:
                    yield dict(id=q["id"],title=article["title"],passage=paragraph["context"],question=q["question"],
                               answers=[a["text"] for a in q["answers"]],offset=q["answers"][0]["answer_start"])


def select(tok,split,excluded=(),excluded_titles=()):
    used={r["passage"] for r in excluded}
    ids={r["id"] for r in excluded}
    norm=lambda t:" ".join(t.replace("_"," ").casefold().split())
    titles=set(map(norm,excluded_titles))
    counts=Counter()
    result=[]
    n={"train":4096,"dev":256,"tydi":128}[split]
    for row in sorted(source(split),key=lambda r:hashlib.sha256(r["id"].encode()).digest()):
        text,title=row["passage"],row["title"]
        if text in used or row["id"] in ids or norm(title) in titles or (split=="dev" and counts[title]>=6):continue
        if len(tok.encode(row["question"],add_special_tokens=False))>64:continue
        offsets=tok(text,add_special_tokens=False,return_offsets_mapping=True).offset_mapping
        if not 0<len(offsets)<=256:continue
        if split=="train":
            start=row["offset"];end=start+len(row["answers"][0]); overlap=[j for j,(a,b) in enumerate(offsets) if b>start and a<end]
            if not overlap or len(overlap)>WIDTH:continue
            i,j=overlap[0],overlap[-1]
            if text[offsets[i][0]:offsets[j][1]].strip()!=row["answers"][0].strip():continue
            row["gold"]=(i,j)
        used.add(text);counts[title]+=1;result.append(row)
        if len(result)==n:break
    return result
