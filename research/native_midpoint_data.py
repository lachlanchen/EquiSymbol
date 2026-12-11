"""Reserve new English–Chinese sentences after excluding previous panels and training."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import tarfile

import numpy as np
import pyarrow.parquet as pq

from radial.native_glyph import codec, prompt_ids
from research.native_copy_data import WORK as READING, screen
from research.native_parallel_data import PUBLIC as PARALLEL, RUN, WORK as PRIOR, norm, prompt, read, sha, source_id, write
from research.vision_paths import raw_root

PUBLIC=Path("evidence/native-balanced-v1")
WORK=RUN/"balanced"


def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    previous=read(PARALLEL/"data.json")
    if sha(PRIOR/"held.json")!=previous["files"]["held.json"] or sha(RUN/"transfer.json")!=read(Path("evidence/native-glyph-v1/transfer-reservation.json"))["roster"]:
        raise ValueError("Earlier panels differ")
    blocked={norm(r[lang]) for r in read(PRIOR/"held.json")+read(RUN/"transfer.json")["translations"] for lang in ("en","zh")}
    opus=raw_root()/"opus100-en-zh/test.parquet"
    flores=raw_root()/"flores101/flores101_dataset.tar.gz"
    if {"opus":sha(opus),"flores":sha(flores)}!=previous["external"]["raw"]:
        raise ValueError("External source files differ from the original editions")
    pairs={"opus":[(r["translation"]["en"],r["translation"]["zh"]) for r in pq.read_table(opus).to_pylist()]}
    with tarfile.open(flores) as archive:
        def lines(lang):
            return archive.extractfile(f"flores101_dataset/devtest/{lang}.devtest").read().decode().splitlines()
        pairs["flores"]=list(zip(lines("eng"),lines("zho_simpl"),strict=True))
    tok=codec()
    pool=[]
    for corpus,group in pairs.items():
        for i,(en,zh) in enumerate(group):
            values={norm(en),norm(zh)}
            if "" in values or values & blocked:
                continue
            if any(len(prompt_ids(tok,[("user",prompt(s,lang))]))>448 for s,lang in ((en,"zh"),(zh,"en"))):
                continue
            key=source_id(corpus,i,en,zh)
            rank=hashlib.sha256(("native-balanced/612129/"+key).encode()).hexdigest()
            pool.append(dict(corpus=corpus,key=key,rank=rank,index=i,en=en,zh=zh,passage=en,questions=[dict(question=zh)]))
    matched,counts,details=screen(pool,tok)
    import ahocorasick
    by_text=defaultdict(set)
    for row in pool:
        for lang in ("en","zh"):
            by_text[norm(row[lang])].add(row["key"])
    machine=ahocorasick.Automaton()
    for key,ids in by_text.items():
        machine.add_word(key,ids)
    machine.make_automaton()
    prior=read(Path("evidence/native-glyph-v1/source-copy/data.json"))["files"]
    if any(sha(READING/f)!=prior[f] for f in ("train.u16","train.json")):
        raise ValueError("Reading corpus differs")
    tokens=np.memmap(READING/"train.u16",mode="r",dtype="<u2")
    windows=read(READING/"train.json")
    hit=set()
    for off,p,n,_ in windows:
        text=tok.decode(tokens[off:off+p+n].tolist(),skip_special_tokens=False)
        for _,ids in machine.iter(norm(text)):
            hit.update(ids)
    matched.update(hit)
    seen=set(blocked);panel=[];numbers=Counter()
    for row in sorted(pool,key=lambda x:(x["corpus"],x["rank"])):
        values={norm(row["en"]),norm(row["zh"])}
        if row["key"] in matched or seen & values or numbers[row["corpus"]]>=64:
            continue
        seen.update(values);numbers[row["corpus"]]+=1
        panel.append({k:v for k,v in row.items() if k not in ("passage","questions")})
    write(WORK/"held.json",panel)
    write(PUBLIC/"data.json",dict(protocol=sha(PUBLIC/"protocol.md"),panel=sha(WORK/"held.json"),
          previous=sha(PARALLEL/"data.json"),admitted=dict(numbers),source_records={**counts,"reading":len(windows)},
          matched={**details,"reading":len(hit)},ids=[{k:r[k] for k in ("key","corpus","index","rank")} for r in panel]))
    print(dict(numbers),flush=True)


if __name__=="__main__":
    prepare()
