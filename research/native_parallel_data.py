"""Pack complete English–Chinese pairs and reserve source-disjoint external sentences."""
from collections import Counter, defaultdict
import hashlib
import json
import re
import sqlite3
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from radial.native_glyph import codec, prompt_ids
from research.native_copy_data import DB, PRIOR, RUN, WORK as READING, read, screen, sha, write
from research.public_qa_data import norm
from research.vision_paths import raw_root

WORK = RUN / "parallel"
PUBLIC = Path("evidence/native-parallel-v1")
INSTRUCTION = {"en":"Translate into English.", "zh":"请翻译成中文。"}


def prompt(source, language):
    return INSTRUCTION[language]+"\n"+source


def source_id(corpus, i, en, zh):
    return hashlib.sha256(f"parallel-v1/{corpus}/{i}/{en}/{zh}".encode()).hexdigest()


def external(tok):
    opus=raw_root()/"opus100-en-zh/test.parquet"
    flores=raw_root()/"flores101/flores101_dataset.tar.gz"
    data={"opus":[(r["translation"]["en"],r["translation"]["zh"]) for r in pq.read_table(opus).to_pylist()]}
    with tarfile.open(flores,"r:gz") as archive:
        def lines(lang):
            return archive.extractfile(f"flores101_dataset/devtest/{lang}.devtest").read().decode().splitlines()
        data["flores"]=list(zip(lines("eng"),lines("zho_simpl"),strict=True))
    candidates=[]
    for corpus, pairs in data.items():
        for index,(en,zh) in enumerate(pairs):
            if not norm(en) or not norm(zh):
                continue
            if max(len(prompt_ids(tok,[("user",prompt(en,"zh"))])),len(prompt_ids(tok,[("user",prompt(zh,"en"))])))>448:
                continue
            candidates.append(dict(key=source_id(corpus,index,en,zh),corpus=corpus,index=index,en=en,zh=zh,
                                   passage=en,questions=[{"question":zh}]))
    matched,counts,details=screen(candidates,tok)
    sys.path.insert(0,str(PRIOR/"deps"))
    import ahocorasick
    addresses=defaultdict(set)
    for row in candidates:
        for lang in ("en","zh"):
            addresses[norm(row[lang])].add(row["key"])
    machine=ahocorasick.Automaton()
    for text,ids in addresses.items():
        machine.add_word(text,ids)
    machine.make_automaton()
    reader_source=read(Path("evidence/native-glyph-v1/source-copy/data.json"))
    if any(sha(READING/k)!=reader_source["files"][k] for k in ("train.json","train.u16")):
        raise ValueError("Reading training files differ")
    tokens=np.memmap(READING/"train.u16",mode="r",dtype="<u2")
    reader_hits=set()
    windows=read(READING/"train.json")
    for off,p,n,_ in windows:
        text=tok.decode(tokens[off:off+p+n].tolist(),skip_special_tokens=False)
        for _,ids in machine.iter(norm(text)):
            reader_hits.update(ids)
    matched.update(reader_hits)
    used=set()
    panel=[]
    for corpus in ("opus","flores"):
        selected=0
        for row in sorted((r for r in candidates if r["corpus"]==corpus),key=lambda r:r["key"]):
            values={norm(row["en"]),norm(row["zh"])}
            if row["key"] in matched or used & values:
                continue
            panel.append({k:row[k] for k in ("key","corpus","index","en","zh")})
            used.update(values)
            selected+=1
            if selected==64:
                break
    write(WORK/"held.json",panel)
    return dict(raw={"opus":sha(opus),"flores":sha(flores)},source_records={**counts,"reader_training":len(windows)},
                per_source_hits={**details,"reader_training":len(reader_hits)},admitted=dict(Counter(r["corpus"] for r in panel)),
                held=[{k:r[k] for k in ("corpus","index","key")} for r in panel])


def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    tok=codec()
    if sha(DB)!=read(Path("evidence/native-glyph-v1/sources.json"))["database"]:
        raise ValueError("Base translation collection differs")
    stats=Counter(); seen=set(); index=[]; offset=0
    tail=[2,1]+tok.encode("assistant\n",add_special_tokens=False).ids
    with (WORK/"pairs.u16.partial").open("wb") as stream, sqlite3.connect(f"file:{DB}?mode=ro&immutable=1",uri=True) as db:
        cursor=db.execute("select payload from samples where domain='translation' order by idx")
        while batch:=cursor.fetchmany(512):
            pairs=[]
            for packed, in batch:
                r=json.loads(packed); en,zh=r["en"].strip(),r["zh"].strip()
                stats["original"]+=1
                if not re.search("[A-Za-z]",en) or not re.search("[\u3400-\u9fff]",zh):
                    stats["language_or_empty"]+=1
                    continue
                pairs.append((en,zh))
            texts=[s for en,zh in pairs for s in ("user\n"+prompt(en,"zh"),zh,"user\n"+prompt(zh,"en"),en)]
            values=tok.encode_batch(texts,add_special_tokens=False)
            for i in range(len(pairs)):
                src_zh,tgt_zh,src_en,tgt_en=[v.ids for v in values[4*i:4*i+4]]
                parts=([1]+src_zh+tail,tgt_zh+[2],[1]+src_en+tail,tgt_en+[2])
                sizes=tuple(map(len,parts))
                if max(sizes[0]+sizes[1],sizes[2]+sizes[3])>257:
                    stats["too_long"]+=1
                    continue
                digest=hashlib.sha256(np.asarray(parts[1]+parts[3],dtype="<u2").tobytes()).digest()
                if digest in seen:
                    stats["duplicate_pieces"]+=1
                    continue
                seen.add(digest)
                words=np.asarray(parts[0]+parts[1]+parts[2]+parts[3],dtype="<u2")
                stream.write(words.tobytes())
                index.append((offset,*sizes));offset+=len(words)
                stats["retained"]+=1
    (WORK/"pairs.u16.partial").replace(WORK/"pairs.u16")
    np.save(WORK/"index.npy",np.asarray(index,dtype=np.int64),allow_pickle=False)
    if sum(v for k,v in stats.items() if k!="original")!=stats["original"]:
        raise ValueError("Unaccounted pairs")
    del index,seen
    panel=external(tok)
    write(PUBLIC/"data.json",dict(counts=dict(stats),packed_tokens=offset,source=sha(DB),
          files={k:sha(WORK/k) for k in ("index.npy","pairs.u16","held.json")},
          protocol=sha(PUBLIC/"protocol.md"),external=panel))
    print(dict(stats),panel["admitted"],flush=True)


if __name__=="__main__":
    prepare()
