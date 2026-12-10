"""Prepare one continual-learning delivery from authenticated ILM FIT and WikiText TRAIN."""
import gzip
import json
from pathlib import Path
from research.vision_paths import ilm_root
from zipfile import ZipFile

import pyarrow.parquet as pq

from research.vision_data import WORK, atom, digest, rank
from research.vision_intake import register

PARENT=ilm_root()
EVIDENCE=PARENT/"references/evidence/shuowen_seal_gloss_data"
ZIP=PARENT/"artifacts/shuowen_codh_source/TE00039.zip"


def build():
    dst=WORK/"book-delivery"
    dst.mkdir(parents=True,exist_ok=True)
    roster=EVIDENCE/"fit.jsonl.gz"
    expected=json.loads((EVIDENCE/"preparation.json").read_text())["files"]["fit.jsonl.gz"]
    if digest(roster.read_bytes())!=expected:
        raise ValueError("Original seal training roster changed")
    seals=[json.loads(r) for r in gzip.open(roster,"rt")]
    chosen={}
    for r in sorted(seals,key=lambda r:rank(r["group"])):
        chosen.setdefault(r["group"],r)
    rows=[]
    images=WORK/"images"
    images.mkdir(exist_ok=True)
    with ZipFile(ZIP) as z:
        for r in list(chosen.values())[:1024]:
            data=z.read(r["member"])
            if digest(data)!=r["source"]:
                raise ValueError("Source seal image changed")
            dest=images/r["source"]
            if not dest.exists():
                dest.write_bytes(data)
            rows.append(dict(prompt="请辨认这个小篆字，并给出《说文解字》的原文。",image="../images/"+r["source"],
                             answer=r["head"]+"。"+r["text"],group="seal/"+r["group"]))
    from research.sweep import WIKI_PINS
    file=Path(".local/wiki/train-00000-of-00001.parquet")
    if digest(file.read_bytes())!=WIKI_PINS["train"]:
        raise ValueError("Original WikiText training shard changed")
    lines=pq.read_table(file,columns=["text"]).column(0).to_pylist()
    import re
    candidates={}
    title="opening"
    for line in lines:
        if re.fullmatch(r" = [^=].*? = \n",line):
            title=line.strip()
        if 350<=len(line.strip())<=850:
            candidates.setdefault(line.strip(),title)
    for text in sorted(candidates,key=rank)[:1024]:
        i=text.find(" ",len(text)//2)
        if i>=0:
            rows.append(dict(prompt="Continue this passage.\n"+text[:i], answer=text[i:].strip(),group="wiki/"+digest(candidates[text].encode())))
    manifest=dst/"supplement.jsonl"
    tmp=manifest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    tmp.replace(manifest)
    atom(Path("evidence/multimodal/book-sources.json"),dict(seal_fit=expected,
         source="CODH TE00039 and Xu Shen, Shuowen Jiezi; WikiText-2 raw TRAIN",
         wiki_train=WIKI_PINS["train"],seal_examples=1024,wiki_examples=len(rows)-1024,
         new_material_file=digest(manifest.read_bytes())))
    return manifest

if __name__=="__main__":
    import sys
    src=build()
    print(src if "--prepare-only" in sys.argv else register([src]))
