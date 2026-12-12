"""Source-only preparation for the learned line reader."""
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
import numpy as np

from research.stream_legend import (BANK,EVIDENCE,ROOT,SHELF,read,write,sha)
from research.vision_paths import ilm_root
RAW = ilm_root()/"data/raw"
L = ROOT/"line-data"
NATIVE = ("ayto","jin-root","jin-affix")
SCANS = ("dou","illustrated","thousand","evolution-2","evolution-supplement")


def database(name):
    return sqlite3.connect("file:"+str(SHELF/f"{name}.sqlite3")+"?mode=ro&immutable=1",uri=True)


def split(page):
    return {0:"test",1:"dev"}.get(int(page)%17,"fit")


def partition(pages):
    parts = {split(p) for p in pages}
    if len(parts)!=1 or not pages:
        return "mixed"
    return next(iter(parts))


def load_sources():
    alphabet = read(BANK/"alphabet.json")["alphabet"]
    # Translate directly into a compact uint16 stream. Start offsets are sampled afresh.
    values = np.zeros(0x110000,dtype=np.uint16)
    values[list(map(ord,alphabet))] = np.arange(len(alphabet))
    L.mkdir(exist_ok=True,parents=True)
    amounts,files = {},{}
    space = re.compile(r"\s+")
    def append(stream,s):
        t = space.sub(" ",unicodedata.normalize("NFC",s)).strip()
        if t:
            a = values[np.frombuffer((t+" ").encode("utf-32-le"), dtype="<u4")]
            keep = np.ones(len(a),bool)
            keep[1:] = (a[1:]!=0)|(a[:-1]!=0)
            stream.write(a[keep].tobytes())
    with (L/"english.u16").open("wb") as en, (L/"chinese.u16").open("wb") as zh:
        def record(name,stream):
            n = stream.tell()//2
            amounts[name] = n-sum(v for k,v in amounts.items() if k.split("/")[0]==name.split("/")[0])
        # Held titles and development documents are never read by this exporter.
        for p in sorted((RAW/"pg19-optical/train").glob("*.txt")):
            files[str(p.relative_to(RAW))] = sha(p)
            append(en,p.read_text(errors="replace"))
        record("en/pg19",en)
        for epoch in ("tang","song"):
            for p in sorted((RAW/f"chinese_poetry_{epoch}").glob("poet.*.json")):
                files[str(p.relative_to(RAW))] = sha(p)
                for item in read(p):
                    append(zh,"".join(item["paragraphs"]))
            record("zh/"+epoch,zh)
        cmrc = RAW/"cmrc2018/cmrc2018_train.json"
        files[cmrc.name] = sha(cmrc)
        for article in read(cmrc)["data"]:
            for par in article["paragraphs"]:
                append(zh,par["context"])
        record("zh/cmrc-train",zh)
        for book in NATIVE:
            files[book] = sha(SHELF/(book+".sqlite3"))
            with database(book) as db:
                for head,body,loc in db.execute("select head,body,locator from entry_plain order by id"):
                    pages = json.loads(loc)["pages"]
                    if partition(pages)=="fit":
                        append(en if book=="ayto" else zh,head+" "+body)
            record(("en/" if book=="ayto" else "zh/")+book, en if book=="ayto" else zh)
        for book in SCANS:
            files[book] = sha(SHELF/(book+".sqlite3"))
            with database(book) as db:
                for page, body in db.execute("select page,text from ocr_reading order by page,box,text"):
                    if split(page)=="fit" and not (book=="evolution-supplement" and page==590):
                        append(zh,body)
            record("zh/"+book,zh)
    assert all(v>0 for v in amounts.values())
    write(EVIDENCE/"line-data.json",dict(source=sha(Path(__file__)),legend=sha(EVIDENCE/"legend.json"),
        sources=files,codepoints=amounts,files={f:sha(L/f) for f in ("english.u16","chinese.u16")}))
    print(amounts)


if __name__ == "__main__":
    load_sources()
