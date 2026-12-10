"""Build a lossless training-only lexicon and freeze two separate story panels."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from research.chat_assets import checksum, fetch

ROOT = Path(".local/story")
OUT = Path("evidence/story")
REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
PINS = {"train":"6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
        "valid":"6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"}
WORDS = re.compile(r" ?[A-Za-z]+| ?[0-9]+|[\s\S]")
SIZE = 8192
BOUNDARY = 256


def key(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def records(path):
    with path.open(encoding="utf8") as stream:
        pending = ""
        for chunk in iter(lambda: stream.read(2**20), ""):
            parts = (pending + chunk).split("<|endoftext|>")
            pending = parts.pop()
            for part in parts:
                if part.strip():
                    yield part.strip()
        if pending.strip():
            yield pending.strip()


class Codec:
    def __init__(self, words):
        self.words = words
        self.index = {s:i for i,s in enumerate(words,257)}

    def encode(self,text):
        ids = []
        for s in WORDS.findall(text):
            if s in self.index:
                ids.append(self.index[s])
            else:
                ids.extend(s.encode())
        return ids

    def decode(self,ids):
        data = bytearray()
        for i in ids:
            if i<256:
                data.append(i)
            elif i>256:
                data.extend(self.words[i-257].encode())
        return data.decode(errors="replace")


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for split,pin in PINS.items():
        url = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}/TinyStoriesV2-GPT4-{split}.txt?download=true"
        fetch(url, ROOT/(split+".txt"), pin)
    valid = {key(t): t for t in records(ROOT/"valid.txt")}
    order = sorted(valid,key=lambda h:hashlib.sha256(("equisymbol-v1:"+h).encode()).digest())
    panels = {s:[{"sha256":h,"text":valid[h]} for h in order[i:i+256]] for s,i in (("dev",0),("test",256))}
    assert all(len(v)==256 for v in panels.values())
    for s,rows in panels.items():
        (ROOT/(s+".json")).write_text(json.dumps(rows,ensure_ascii=False))
    used = set(valid)
    stats = Counter()
    rows = []
    for t in records(ROOT/"train.txt"):
        h=key(t)
        if h in used:
            continue
        used.add(h)
        rows.append(t)
        if len(rows)<=32768:
            stats.update(x for x in WORDS.findall(t) if len(x.encode())>1)
        if len(rows)==350000:
            break
    words=sorted(stats,key=lambda w:(-stats[w],w))[:SIZE-257]
    assert len(words)==SIZE-257 and len(rows)==350000
    codec=Codec(words)
    freq=np.zeros(SIZE,dtype=np.int64)
    count=0
    tmp=ROOT/"train.u16.tmp"
    with tmp.open("wb") as stream:
        for start in range(0,len(rows),1024):
            ids=[]
            for t in rows[start:start+1024]:
                seq=codec.encode(t)
                assert codec.decode(seq)==t
                ids.extend([BOUNDARY,*seq])
            a=np.asarray(ids,dtype="<u2")
            stream.write(a.tobytes())
            freq+=np.bincount(a,minlength=SIZE)
            count+=len(a)
    tmp.replace(ROOT/"train.u16")
    ranks=np.argsort(-freq,kind="stable").tolist()
    # Mix frequencies across groups so the commonest 256 pieces occupy distinct roots.
    layout=np.asarray(ranks).reshape(32,256).T.reshape(-1).tolist()
    (ROOT/"codec.json").write_text(json.dumps(dict(words=words,layout=layout),ensure_ascii=False))
    manifest=dict(source_revision=REV,source_sha256=PINS,training_stories=len(rows),unique_validation=len(valid),
                  train_tokens=count,train_bytes=sum(len(t.encode()) for t in rows),train_sha256=checksum(ROOT/"train.u16"),
                  codec_sha256=checksum(ROOT/"codec.json"),panels={s:[r["sha256"] for r in rs] for s,rs in panels.items()})
    (OUT/"corpus.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print({k:v for k,v in manifest.items() if k!="panels"},flush=True)


if __name__=="__main__":
    build()
