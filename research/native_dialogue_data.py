"""Real conversation histories, kept separate by source conversation and held prompt."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from radial.native_glyph import EOS, codec, prompt_ids
from research.native_glyph_data import PUBLIC, RUN, put, sha
from research.vision_paths import raw_root

WORK=RUN/"dialogue"
UPSTREAM="fdf72ae0827c1cda404aff25b6603abec9e3399b"
OASST={
    "train":("train-00000-of-00001-b42a775f407cee45.parquet","bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e"),
    "dev":("validation-00000-of-00001-134b8fd0c89408b6.parquet","24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416"),
}


def digest(s):
    return hashlib.sha256(" ".join(s.split()).casefold().encode()).hexdigest()


def openassistant(split):
    name,expected=OASST[split]
    path=RUN/"oasst1"/name
    if sha(path)!=expected:
        raise ValueError("Original conversation corpus differs")
    cols=["message_id","parent_id","message_tree_id","lang","text","role","review_result","rank","deleted","synthetic"]
    nodes={r["message_id"]:r for r in pq.read_table(path,columns=cols).to_pylist()}
    for r in nodes.values():
        if (r["role"]!="assistant" or r["lang"] not in ("en","zh") or not r["review_result"]
            or r["rank"] not in (None,0) or r["synthetic"] or r["deleted"]):
            continue
        chain=[]
        cur=r
        while cur is not None and not cur["deleted"] and not cur["synthetic"] and cur["text"].strip():
            chain.append(("assistant" if cur["role"]=="assistant" else "user",cur["text"].strip()))
            if cur["parent_id"] is None:
                break
            cur=nodes.get(cur["parent_id"])
        if cur is None or cur["parent_id"] is not None:
            continue
        chain.reverse()
        if len(chain)<2 or any(role!=("assistant" if i%2 else "user") for i,(role,_) in enumerate(chain)):
            continue
        yield "oasst_"+r["lang"],r["message_tree_id"],chain[:-1],chain[-1][1]


def crosswoz(split):
    name="train" if split=="train" else "val"
    with ZipFile(raw_root()/f"crosswoz/{name}.json.zip") as z:
        data=json.loads(z.read(f"{name}.json"))
    for group,row in data.items():
        chain=[]
        for m in row["messages"]:
            role={"usr":"user","sys":"assistant"}[m["role"]]
            if role=="assistant" and chain and chain[-1][0]=="user":
                yield "crosswoz","cross/"+group,chain.copy(),m["content"]
            chain.append((role,m["content"]))


def examples(split):
    yield from openassistant(split)
    yield from crosswoz(split)


def build():
    WORK.mkdir(parents=True,exist_ok=True)
    tok=codec()
    reserved=set()
    groups={}
    numbers={}
    bindings={}
    for split in ("dev","train"):
        index,trees,turns=[],set(),Counter()
        with (WORK/(split+".u16")).open("wb") as f:
            for domain,group,history,answer in examples(split):
                identity=digest(json.dumps(history,ensure_ascii=False))
                if split=="dev":
                    reserved.add(identity)
                elif identity in reserved:
                    continue
                prefix=prompt_ids(tok,history)[-288:]
                full=tok.encode(answer,add_special_tokens=False).ids+[EOS]
                target=full[:min(256,513-len(prefix))]
                if not target:
                    continue
                pos=f.tell()//2
                np.asarray(prefix+target,dtype="<u2").tofile(f)
                index.append([pos,len(prefix),len(target),domain,group])
                trees.add(group)
                turns[(domain,"multi" if len(history)>1 else "single")]+=1
        groups[split]=trees
        put(WORK/(split+".json"),index)
        numbers[split]=dict(rows=len(index),families=len(trees),composition={"/".join(k):v for k,v in turns.items()})
        for file in (split+".u16",split+".json"):
            bindings[file]=sha(WORK/file)
    if groups["dev"] & groups["train"]:
        raise ValueError("Held conversation trees occur in training")
    put(PUBLIC/"dialogue-data.json",dict(revision=UPSTREAM,counts=numbers,files=bindings,
        sources=dict(openassistant={s:t[1] for s,t in OASST.items()},
                     crosswoz={k:sha(raw_root()/f"crosswoz/{k}.json.zip") for k in ("train","val")}),
        protocol=sha(PUBLIC/"dialogue-protocol.md")))


if __name__=="__main__":
    build()
