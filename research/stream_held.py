"""Read-only, pinned public exams. Only negative matches reach training."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import gzip
import hashlib
import json
import re
import sys
import unicodedata

import pyarrow.parquet as pq

from research.stream_legend import ROOT,EVIDENCE,sha,write,read
from research.vision_paths import ilm_root
from research.stream_corpora import SOURCES,DOWNLOAD,catalog,get_file
from research.public_qa_data import FILES,RAW,WORK

EXAMS = {
    "arc-easy":("allenai/ai2_arc","210d026faf9955653af8916fad021475a3f00453",
                ["ARC-Easy/test-00000-of-00001.parquet"]),
    "hellaswag":("Rowan/hellaswag","218ec52e09a7e7462a5400043bb9a69a41d06b76",
                 ["data/validation-00000-of-00001.parquet"]),
    "boolq":("google/boolq","35b264d03638db9f4ce671b711558bf7ff0f80d5",
            ["data/validation-00000-of-00001.parquet"])
}
LOCK=EVIDENCE/"language-reservation.json"
LOCAL=ROOT/"private"
NATIVE=Path(".local/native-glyph-v1")
MLQA=ilm_root()/"data/raw/mlqa/MLQA_V1.zip"
C3=ilm_root()/"data/evaluation/c3_m_development_v1/data"
OLD=[NATIVE/"grounded-reading/panel.json",NATIVE/"source-copy/held.json",NATIVE/"parallel/held.json"]
CLEAN = re.compile(r"[\W_]+",re.UNICODE)


def norm(text):
    return CLEAN.sub("",unicodedata.normalize("NFKC",text).casefold())


def exam(name):
    if name=="arc":
        return pq.read_table(RAW/"arc.parquet").to_pylist()
    if name.startswith("mlqa-"):
        lang=name.split("-")[1]
        with ZipFile(MLQA) as f:
            return json.loads(f.read(f"MLQA_V1/test/test-context-{lang}-question-{lang}.json"))["data"]
    if name.startswith("c3-"):
        return read(C3/(name+"-dev.json"))
    return pq.read_table(DOWNLOAD/name/EXAMS[name][2][0]).to_pylist()


def phrases():
    for name in ["arc","arc-easy","hellaswag","boolq"]:
        for row in exam(name):
            if name=="hellaswag":
                yield name,"context",row["ctx"]
                for choice in row["endings"]:
                    yield name,"context",row["ctx"]+" "+choice
            elif name=="boolq":
                yield name,"question",row["question"]
                yield name,"context",row["passage"]
            else:
                yield name,"question",row["question"]
    for lang in ["en","zh"]:
        for corpus in ["mlqa","xquad"]:
            key=corpus+"-"+lang
            rows=exam(key) if corpus=="mlqa" else read(RAW/("xquad."+lang+".json"))["data"]
            for page in rows:
                for par in page["paragraphs"]:
                    yield key,"context",par["context"]
                    for q in par["qas"]:
                        yield key,"question",q["question"]
        for row in (RAW/f"mgsm_{lang}.tsv").read_text().splitlines():
            yield "mgsm-"+lang,"question",row.split("\t")[0]
    for key in ("c3-m","c3-d"):
        for lines,qs,_ in exam(key):
            yield key,"context","".join(lines)
            for q in qs:
                yield key,"question",q["question"]
    for path in OLD:
        for row in read(path):
            if "passage" in row:
                yield path.parent.name,"context",row["passage"]
                for item in row["questions"]:
                    yield path.parent.name,"question",item["question"]
            else:
                for src in ["en","zh"]:
                    yield "translation","parallel",row[src]


def reserve():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    SOURCES.update(EXAMS)
    specs=[]
    for name in EXAMS:
        specs.extend(catalog(name))
    for item in specs:
        get_file(item)
    bindings={str(p.relative_to(ilm_root())) if p.is_absolute() else str(p):sha(p)
              for p in [MLQA,C3/"c3-m-dev.json",C3/"c3-d-dev.json",*OLD]}
    for name,digest in FILES.items():
        if sha(RAW/name)!=digest:
            raise ValueError("Public QA binding")
        bindings[str(RAW/name)]=digest
    words={}
    lengths=Counter()
    short=Counter()
    for key,kind,text in phrases():
        lengths[key+"/"+kind]+=1
        t=norm(text)
        if len(t)<(8 if kind=="question" else 12):
            short[key]+=1
            continue
        if kind=="context" and len(t)>60:
            for offset in {0,(len(t)-48)//2,len(t)-48}:
                words.setdefault(t[offset:offset+48],key)
        else:
            words.setdefault(t,key)
    LOCAL.mkdir(exist_ok=True,parents=True)
    dest=LOCAL/"exclude.json.gz"
    dest.write_bytes(gzip.compress(json.dumps(words,ensure_ascii=False,sort_keys=True).encode(),mtime=0))
    write(LOCK,dict(source=sha(Path(__file__)),files=bindings,external=specs,counts=dict(lengths),
                    too_short=dict(short),signatures=len(words),exclude=sha(dest)))
    print(len(words),lengths,short,sha(LOCK))


class Reject:
    def __init__(self):
        try:
            import ahocorasick
        except ModuleNotFoundError:
            sys.path.insert(0,str(WORK/"deps"))
            import ahocorasick
        data=LOCAL/"exclude.json.gz"
        if sha(data)!=read(LOCK)["exclude"]:
            raise ValueError("Protected text signatures differ")
        self.engine=ahocorasick.Automaton()
        for phrase,owner in json.loads(gzip.decompress(data.read_bytes())).items():
            self.engine.add_word(phrase,owner)
        self.engine.make_automaton()

    def check(self,text):
        return next(self.engine.iter(norm(text)),(None,None))[1]


if __name__=="__main__":
    reserve()
