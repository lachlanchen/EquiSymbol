"""Stream training documents to verified uint16 blocks, with document boundaries and keys."""
from pathlib import Path
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import time
import re
import os
import sys
import struct
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import orjson
from research.stream_held import ROOT,EVIDENCE,LOCK,read,write,sha,DOWNLOAD
from research.stream_filter import FastReject,content_key,split
from research.stream_vocabulary import DEST
from research.vision_paths import ilm_root
from radial.stream_codec import StreamCodec,START,END

STORE=ROOT/"documents"
CARDS=EVIDENCE/"documents"
GROUPS=("early-books","minimind","wikipedia-en","wikipedia-zh","cosmopedia","csg","fineweb","stories")
STORY=Path(".local/story/train.txt")
MINI=ilm_root()/"artifacts/e66_workstation/source.jsonl"
META=ilm_root()/"artifacts/e66b_like_text/B/manifest.json"
REC=struct.Struct("<Q16sI")
WS=re.compile(r"[\u0000-\u0008\u000b-\u001f]+")
SIMPLE=re.compile(r"(.)\1{17,}")


def shard(item):
    k,p=item["key"],item["name"]
    if k=="wiki":
        return "wikipedia-"+p.split("/")[0].split(".")[-1]
    if k=="education":
        return "cosmopedia" if p.startswith("cosmopedia-") else "fineweb"
    return k


def documents(group,sources,removed):
    if group=="stories":
        sources["TinyStories"]=sha(STORY)
        buf=[]
        with STORY.open() as f:
            for line in f:
                head,sep,tail=line.partition("<|endoftext|>")
                if "<|endoftext|>" in tail:
                    raise ValueError("Multiple story boundaries on one line")
                buf.append(head)
                if sep:
                    yield "".join(buf)
                    buf=[tail]
            if buf:
                yield "".join(buf)
    elif group=="minimind":
        sources["pretrain_t2t_mini.jsonl"]=sha(MINI)
        if sha(MINI)!=read(META)["file_sha256"]:
            raise ValueError("Original MiniMind file differs")
        with MINI.open("rb") as f:
            for ln in f:
                s=orjson.loads(ln)["text"]
                if int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%100==0:
                    removed["previous-document-pool"]+=1
                    continue
                yield s
    elif group=="early-books":
        for path in sorted((ilm_root()/"data/raw/pg19-optical/train").glob("*.txt")):
            sources["PG19/"+path.name]=sha(path)
            yield path.read_text(errors="replace")
        for era in ("tang","song"):
            for path in sorted((ilm_root()/("data/raw/chinese_poetry_"+era)).glob("poet.*.json")):
                sources[era+"/"+path.name]=sha(path)
                for obj in read(path):
                    yield obj.get("title","")+"\n"+obj.get("author","")+"\n"+"\n".join(obj["paragraphs"])
    else:
        specs=[s for s in read(DOWNLOAD/"plan.json") if shard(s)==group]
        assert specs,group
        for spec in specs:
            path=DOWNLOAD/spec["key"]/spec["name"]
            if not path.is_file() or sha(path)!=spec["sha256"]:
                raise ValueError("Unpublished or mismatched shard "+str(path))
            sources[spec["name"]]=spec["sha256"]
            table=pq.ParquetFile(path)
            for batch in table.iter_batches(768,columns=["text"],use_threads=False):
                for row in batch.column(0).to_pylist():
                    if row:
                        yield row
                    else:
                        removed["empty"]+=1


def rows(group,codec,guard):
    STORE.mkdir(exist_ok=True,parents=True)
    dest=STORE/group
    dest.mkdir(exist_ok=True)
    report=CARDS/(group+".json")
    if report.exists():
        record=read(report)
        assert all(sha(dest/f)==s for f,s in record["files"].items())
        print(group,"restored",record["tokens"])
        return
    start=time.monotonic()
    files={}
    seen=set()
    remove=Counter()
    chars,tokens,counts=Counter(),Counter(),Counter()
    firsts=Counter()
    dig=hashlib.sha256()
    with ExitStack() as stack:
        outputs={k:tuple(stack.enter_context((dest/(k+ext)).open("wb",buffering=2**20))
                         for ext in (".u16",".idx")) for k in ("fit","dev","test")}
        for i,s in enumerate(documents(group,files,remove)):
            s=s.strip()
            key=content_key(s)
            part=split(key)
            if key in seen:
                remove["duplicate"]+=1
                continue
            if len(s)<(10 if group=="early-books" else 48) or "\ufffd" in s:
                remove["size-or-unicode"]+=1
                continue
            s=WS.sub(" ",s)
            if len(s)>1000000 and group!="early-books":
                remove["extreme-length"]+=1
                continue
            if group not in ("early-books","stories","minimind") and (
                    SIMPLE.search(s) or s.count("://")>max(7,len(s)//160)):
                remove["repetitive-or-links"]+=1
                continue
            hit=guard.check(s)
            if hit:
                remove["overlap/"+hit]+=1
                continue
            seen.add(key)
            ids=codec.engine.encode_ordinary(s)
            values=np.asarray([START,*ids,END],dtype="<u2")
            if counts[part]<16 or i%4096==0:
                assert codec.decode(ids)==s
                firsts[part]+=1
            h,fn=outputs[part]
            fn.write(REC.pack(tokens[part],key,len(values)))
            h.write(values.tobytes())
            dig.update(key)
            counts[part]+=1
            tokens[part]+=len(values)
            chars[part]+=len(s)
            if counts["fit"]%40000==0 or counts["fit"]==10000:
                print(group,i,counts["fit"],tokens["fit"],round(time.monotonic()-start,2),flush=True)
    if not counts["fit"]:
        raise ValueError(group)
    info=dict(collection=group,sources=files,files={p.name:sha(p) for p in sorted(dest.iterdir())},
              train_script=sha(Path(__file__)),codec=codec.sha,screen=sha(LOCK),
              filter=sha("research/stream_filter.py"),ordered_keys=dig.hexdigest(),
              removed=dict(remove),documents=dict(counts),tokens=dict(tokens),characters=dict(chars),
              roundtrips=dict(firsts),seconds=time.monotonic()-start)
    write(report,info)
    print("closed",group,dict(tokens),sha(report),info["seconds"])


def main():
    tasks=sys.argv[1:] or GROUPS
    assert all(g in GROUPS for g in tasks)
    guard=FastReject()
    codec=StreamCodec.load(DEST)
    assert codec.sha==read(EVIDENCE/"vocabulary.json")["sha256"]
    for group in tasks:
        rows(group,codec,guard)


if __name__=="__main__":
    main()
