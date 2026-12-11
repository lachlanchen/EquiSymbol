"""Build the private continual-learning roster from original dictionary and QA records."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from bs4 import BeautifulSoup
from research.chat_assets import checksum
from research.vision_book_round import ZIP, EVIDENCE
from research.vision_data import WORK, atom, digest, rank, write_manifest
from research.vision_intake import raster_id
from research.vision_paths import ilm_root
from research.vision_reproduce import prepare

OUT = Path("evidence/multimodal/reference-books")
STAGE = (WORK/"reference-book-stage").resolve()
LOCAL = STAGE/".local/multimodal"
HAN = r"[\u3400-\u9fff\U00020000-\U000323af]"


def normalize(text):
    return "".join(unicodedata.normalize("NFKC",text).casefold().split())


def epub_rows(path):
    entries = []
    with ZipFile(path) as archive:
        for member in sorted(n for n in archive.namelist() if n.endswith(".xhtml")):
            book = BeautifulSoup(archive.read(member), "html.parser")
            for i, heading in enumerate(book.find_all("h3")):
                label = heading.get_text(strip=True)
                match = re.fullmatch(f"({HAN})(?:[（(]({HAN})[）)])?", label)
                if not match:
                    continue
                aliases = set(filter(None,match.groups()))
                for node in heading.find_next_siblings():
                    if node.name in ("h1","h2","h3"):
                        break
                    if node.name != "p" or not node.strong or node.strong.get_text(strip=True)!="构成":
                        continue
                    for cite in node.select("a.Note, sup"):
                        cite.decompose()
                    node.strong.decompose()
                    answer=node.get_text(strip=True).strip(" ：:")
                    if 8<=len(answer)<=640 and not re.search(r"参[照见看]前文|参[照见看]上文",answer):
                        entries.append(dict(aliases=aliases,head=match[1],answer=answer,address=f"{member}#heading-{i}"))
                    break
    # A repeated or variant heading belongs to the same split however it is written.
    families={}
    for row in entries:
        connected=set(row["aliases"])
        for char in row["aliases"]:
            connected.update(families.get(char,()))
        for char in connected:
            families[char]=connected
    for row in entries:
        row["aliases"]=families[row["head"]]
    return entries


def build():
    parent=ilm_root()
    book=Path(os.environ.get("EQUISYMBOL_ORACLE_EPUB",Path.home()/"Downloads/甲骨文小字典.epub"))
    cmrc=parent/"data/raw/cmrc2018/cmrc2018_train.json"
    fit=EVIDENCE/"fit.jsonl.gz"
    expected=json.loads((EVIDENCE/"preparation.json").read_text())["files"][fit.name]
    if checksum(fit)!=expected:
        raise ValueError("Unverified Kyoto training catalogue")
    old=WORK/"book-delivery/supplement.jsonl"
    previous=[json.loads(row) for row in old.read_text().splitlines()]
    if checksum(old)!=json.loads(Path("evidence/multimodal/book-sources.json").read_text())["new_material_file"]:
        raise ValueError("Previous delivery changed")
    seen={r["answer"].split("。",1)[0] for r in previous if r.get("image")}
    catalogue=[json.loads(row) for row in gzip.open(fit,"rt")]
    used_seals=set(json.loads(Path("evidence/multimodal/transfer/roster.json").read_text())["seals"])
    forbidden={r["head"] for r in catalogue if r["source"] in used_seals}
    commons=parent/"references/evidence/character_history_cross_source/sources.json"
    forbidden.update(f["head"] for f in json.loads(commons.read_text())["files"])
    forbidden.update(("休","雨"))
    entries=epub_rows(book)
    allowed=[r for r in entries if not r["aliases"]&forbidden]
    unique={}
    for r in allowed:
        key="".join(sorted(r["aliases"]))
        unique.setdefault(key,r)
    ordered=sorted(unique,key=lambda k:rank("formation/"+k))
    reserved_keys=[k for k in ordered if not set(k)&seen][:32]
    evaluation=reserved_keys[:24]
    development=reserved_keys[24:]
    if len(reserved_keys)!=32:
        raise ValueError("Too few reserved book families")
    reserved={c for k in reserved_keys for c in k}
    pools={"formation":[],"seal":[],"cmrc":[]}
    trials=[]
    book_dev=[]
    for key in ordered:
        r=unique[key]
        head=r["head"]
        item=dict(prompt=f"据《甲骨文小字典》，「{head}」的早期字形是怎样构成的？",answer=r["answer"],
                  family="formation/"+key,address=r["address"],head=head)
        if key in evaluation:
            trials.append(dict(**item,task="formation",probe=f"请说明古文字「{head}」是怎样构成的。"))
        elif key in development:
            book_dev.append(item)
        else:
            pools["formation"].append(item)
    blocked_heads=forbidden|reserved|seen
    prior_families={r["group"] for r in previous if r.get("image")}
    by_head={}
    for r in sorted(catalogue,key=lambda r:rank(r["group"])):
        if r["head"] not in blocked_heads and "seal/"+r["group"] not in prior_families:
            by_head.setdefault(r["head"],r)
    hist={}
    for row in previous:
        if row.get("image"):
            hist[raster_id((WORK/"images"/Path(row["image"]).name).read_bytes())]=True
    with ZipFile(ZIP) as z:
        for r in by_head.values():
            src=z.read(r["member"])
            if digest(src)!=r["source"]:
                raise ValueError("Corrupt seal image")
            pix=raster_id(src)
            if pix in hist:
                continue
            hist[pix]=True
            dest=WORK/"images"/r["source"]
            if not dest.exists():
                dest.write_bytes(src)
            head=r["head"]
            alias=next((k for k in ordered if head in k),head)
            pools["seal"].append(dict(prompt="请辨认这个小篆字，并给出《说文解字》的原文。",
                answer=head+"。"+r["text"],image=r["source"],family="formation/"+alias,address=r["member"],head=head))
    deny_titles=set()
    deny_contexts=set()
    xquad={}
    for lang in ("zh","en"):
        p=parent/f"data/raw/xquad/xquad.{lang}.json"
        xquad[lang]=checksum(p)
        for article in json.loads(p.read_text())["data"]:
            deny_titles.add(normalize(article["title"]))
            deny_contexts.update(normalize(x["context"]) for x in article["paragraphs"])
    articles={}
    for a in json.loads(cmrc.read_text())["data"]:
        title=normalize(a["title"])
        if not title or title in deny_titles:
            continue
        for para in a["paragraphs"]:
            ctx=para["context"]
            if len(ctx)>960 or normalize(ctx) in deny_contexts:
                continue
            for q in para["qas"]:
                valid=[ref["text"] for ref in q["answers"] if ref["text"] and
                       ctx[ref["answer_start"]:ref["answer_start"]+len(ref["text"])]==ref["text"]]
                if valid:
                    articles.setdefault(title,[]).append(dict(prompt=ctx+"\n\n"+q["question"]+"\n请直接引用原文回答。",
                        answer=valid[0],family="cmrc/"+title,address=q["id"]))
    for answers in articles.values():
        pools["cmrc"].append(min(answers,key=lambda q:rank(q["address"])))
    # Keep linked source families out of the opposing fold, including book/photograph variants.
    hold=set(r["family"] for r in trials+book_dev)
    for kind,count in (("seal",12),("cmrc",8)):
        eligible=sorted({r["family"] for r in pools[kind]}-hold,key=lambda x:rank("development/"+x))
        hold.update(eligible[:count])
    held=[dict(r,source_kind="formation") for r in book_dev]
    for kind,count in (("seal",12),("cmrc",8)):
        selected=[r for r in pools[kind] if r["family"] in hold]
        held.extend(dict(r,source_kind=kind) for r in selected[:count])
    train=[dict(r,source_kind=kind) for kind,rows in pools.items() for r in rows if r["family"] not in hold]
    if len(held)!=28 or len(trials)!=24:
        raise RuntimeError("Wrong evaluation cohort")
    train.sort(key=lambda r:rank(r["source_kind"]+"/"+r["address"]))
    def native(r):
        return dict(task="new_material",group=digest(r["family"].encode()),prompt=r["prompt"],answer=r["answer"],
                    source=r["source_kind"],**({"image":r["image"]} if "image" in r else {}))
    prepare(STAGE)
    w=LOCAL/"reference-books"
    w.mkdir(parents=True,exist_ok=True)
    manifest=LOCAL/"queue/reference-books.jsonl"
    train_meta=write_manifest(manifest,[native(r) for r in train])
    held_meta=write_manifest(LOCAL/"intake/reference-books.held.jsonl",[native(r) for r in held])
    write_manifest(w/"formation-test.jsonl",trials)
    pin=json.loads(Path("evidence/multimodal/retention/result.json").read_text())["parent"]
    adapter=STAGE/"models/vision-chat/adapter.safetensors"
    if not adapter.exists():
        import shutil
        src=Path("models/vision-chat/adapter.safetensors")
        if checksum(src)!=pin:
            raise ValueError("Starting adapter differs")
        shutil.copyfile(src,adapter)
    out=dict(protocol=checksum(Path("research/vision-reference-books.md")),implementation=checksum(Path(__file__)),parent=pin,
        sources=dict(epub=checksum(book),cmrc=checksum(cmrc),catalogue=expected,commons=checksum(commons),xquad=xquad),
        eligible_formation_rows=len(entries),training_counts=dict(Counter(r["source_kind"] for r in train)),
        development_counts=dict(Counter(r["source_kind"] for r in held)),test_families=len(trials),
        train=train_meta,development=held_meta,test=checksum(w/"formation-test.jsonl"))
    if (OUT/"preparation.json").exists() and json.loads((OUT/"preparation.json").read_text())!=out:
        raise ValueError("Changed source selection")
    atom(OUT/"preparation.json",out)
    print(train_meta, out["training_counts"],flush=True)


if __name__=="__main__":
    build()
