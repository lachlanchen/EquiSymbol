"""Prepare a deterministic, local-only bilingual instruction corpus."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from transformers import AutoTokenizer

from research.chat_assets import CHECKPOINT, checksum

WORK = Path(".local/general-chat")
PUBLIC = Path("evidence/general-chat")
LIMIT = 512


def key(text):
    return sha256(" ".join(text.split()).casefold().encode()).hexdigest()


def write(path, obj):
    stage=path.with_suffix(path.suffix+".tmp")
    stage.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    stage.replace(path)


def cross(path):
    with ZipFile(path) as z:
        return json.loads(z.read(path.name.removesuffix(".zip")))


def turns(group,conversation):
    history=[]
    for item in conversation["messages"]:
        role={"usr":"user","sys":"assistant"}[item["role"]]
        text=item["content"].strip()
        if role=="assistant" and history and history[-1]["role"]=="user" and text:
            yield ("crosswoz",group,history.copy(),text)
        history.append(dict(role=role,content=text))


def prep(root, compact=False):
    from random import Random
    WORK.mkdir(parents=True,exist_ok=True)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    paths={"dolly":root/"databricks_dolly_15k/databricks-dolly-15k.jsonl",
           **{s:root/("alpaca_"+s+".json") for s in ("en","zh")},
           **{"cross_"+s:root/"crosswoz"/(s+".json.zip") for s in ("train","val","test")}}
    dollies=[]
    for line in paths["dolly"].read_text().splitlines():
        d=json.loads(line)
        prompt=(d["instruction"]+"\n\n"+d["context"]).strip()
        dollies.append(("dolly",key(prompt),[dict(role="user",content=prompt)],d["response"]))
    groups=sorted({r[1] for r in dollies},key=lambda k:key("dolly-panel-v1-"+k))
    dev,test=set(groups[:128]),set(groups[128:256])
    panels={"dev":[r for r in dollies if r[1] in dev],"test":[r for r in dollies if r[1] in test]}
    for split,src in [("dev","val"),("test","test")]:
        conv=cross(paths["cross_"+src])
        for g in sorted(conv,key=lambda g:key("cross-panel-v1-"+src+g))[:64]:
            panels[split].extend(turns(src+"/"+g,conv[g]))
    def promptkey(r):
        return key(json.dumps(r[2],ensure_ascii=False,sort_keys=True))
    reserved={promptkey(r) for p in panels.values() for r in p}
    def training():
        yield from (r for r in dollies if r[1] not in dev|test)
        for lang in ("en","zh"):
            for d in json.loads(paths[lang].read_bytes()):
                prompt=(d["instruction"]+"\n\n"+d["input"]).strip()
                yield ("alpaca_"+lang,key(prompt),[dict(role="user",content=prompt)],d["output"])
        for g,conversation in cross(paths["cross_train"]).items():
            yield from turns("train/"+g,conversation)
    tok=AutoTokenizer.from_pretrained(Path("models/minimind-factored") if compact else CHECKPOINT,local_files_only=True)
    # Derive exact role wrappers from the release; no textual system message.
    def template(messages):
        return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False,open_thinking=False)
    counts=Counter()
    for split,records in [("dev",panels["dev"]),("test",panels["test"]),("train",training())]:
        seen=set(); index=[]; pending=[]
        path=WORK/(split+".i32")
        def flush(out):
            if not pending:return
            prefixes=tok([template(r[2]) for r in pending],add_special_tokens=False)["input_ids"]
            targets=tok([r[3] for r in pending],add_special_tokens=False)["input_ids"]
            for (source,group,_,_),p,a in zip(pending,prefixes,targets):
                # Preserve the final user turn and assistant boundary; capping a long
                # target never creates an artificial training stop.
                p2=p[-384:]
                a2=(a+[tok.eos_token_id])[:LIMIT-len(p2)]
                counts[f"{split}/{source}/prefix_truncated"]+=len(p2)<len(p)
                counts[f"{split}/{source}/answer_truncated"]+=len(a2)<len(a)+1
                pos=out.tell()//4
                out.write(np.asarray(p2+a2,dtype="<i4").tobytes())
                index.append([pos,len(p2),len(a2),source,group])
                counts[f"{split}/{source}/rows"]+=1
                counts[f"{split}/{source}/targets"]+=len(a2)
            pending.clear()
        with path.with_suffix(".tmp").open("wb") as f:
            for r in records:
                k=promptkey(r)
                if k in seen or (split=="train" and k in reserved) or not r[3].strip() or not r[2][-1]["content"].strip():
                    counts[f"{split}/{r[0]}/excluded"]+=1
                    continue
                seen.add(k);pending.append(r)
                if len(pending)==128:flush(f)
            flush(f)
        path.with_suffix(".tmp").replace(path)
        if split=="train":Random(20261211).shuffle(index)
        write(WORK/(split+".json"),index)
    write(PUBLIC/"data.json",dict(sources={k:checksum(p) for k,p in paths.items()},counts=dict(counts),
            files={p.name:checksum(p) for p in WORK.iterdir() if p.suffix in (".i32",".json") and p.stem in ("train","dev","test")}))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--compact",action="store_true")
    a=p.parse_args()
    if a.compact:
        WORK=Path(".local/compact-general")
        PUBLIC=Path("evidence/compact-general")
    prep(a.source,a.compact)
