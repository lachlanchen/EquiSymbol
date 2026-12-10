"""Evaluate bounded free reading on unused paragraphs, without fitting."""
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from radial.bounded import answer
from radial.reading import Reader, RELEASE
from research.chat_assets import CHECKPOINT, WEIGHTS, checksum
from research.reading_data import grade
from research.span_data import source
from research.sweep import write

OUT = Path("evidence/bounded")
ARMS = ("bounded", "base", "static", "full")


def select(tokenizer):
    previous = set()
    for file in (RELEASE/"fit.json", Path("models/radial-span/fit.json")):
        previous.update(json.loads(file.read_text())["ids"])
    for panel in ("reading/squad", "constrained/dev", "constrained/tydi", "span/squad", "span/tydi"):
        previous.update(r["id"] for r in json.loads(Path("evidence", panel+".json").read_text())["rows"])
    used = set()
    found = set()
    for split in ("train", "dev", "tydi"):
        for r in source(split):
            if r["id"] in previous:
                used.add(r["passage"])
                found.add(r["id"])
    assert found == previous
    panels = {}
    for split in ("dev", "tydi"):
        counts = Counter()
        rows = []
        for r in sorted(source(split), key=lambda r: hashlib.sha256(r["id"].encode()).digest()):
            if r["id"] in previous or r["passage"] in used or (split == "dev" and counts[r["title"]] >= 4):
                continue
            if len(tokenizer.encode(r["question"], add_special_tokens=False)) > 64 or len(tokenizer.encode(r["passage"], add_special_tokens=False)) > 256:
                continue
            previous.add(r["id"])
            used.add(r["passage"])
            counts[r["title"]] += 1
            rows.append(r)
            if len(rows) == 128:
                break
        panels[split] = rows
    return panels


def metrics(records):
    titles = list(dict.fromkeys(r["title"] for r in records))
    groups = [[i for i,r in enumerate(records) if r["title"] == title] for title in titles]
    draws = np.random.default_rng(1907).integers(len(groups), size=(10000,len(groups)))
    weights = np.asarray(list(map(len,groups)))[draws].sum(1)
    result = {}
    base = np.array([r["base"]["grade"] for r in records])
    for mode in ARMS:
        arr = np.array([r[mode]["grade"] for r in records])
        diff = arr-base
        group_sums = np.array([diff[g].sum(0) for g in groups])
        ci = np.quantile(group_sums[draws].sum(1)/weights[:,None], [.025,.975], axis=0).T
        result[mode] = dict(exact=int(arr[:,0].sum()), f1=arr[:,1].mean(), ci=ci.tolist(),
                            exact_gains=int((diff[:,0]>0).sum()), exact_losses=int((diff[:,0]<0).sum()),
                            changed=sum(r[mode]["text"]!=r["base"]["text"] for r in records),
                            caps=sum(r[mode]["stop"]=="length" for r in records))
    return dict(questions=len(records), titles=len(titles), arms=result,
                meets_margins=bool(len(records)>=64 and min(x[0] for x in result["bounded"]["ci"])>-.03))


def main():
    assert torch.cuda.device_count() == 1 and checksum(CHECKPOINT/"model.safetensors") == WEIGHTS
    torch.set_num_threads(2)
    reader = Reader(device="cuda")
    reader.restore(modes=("radial","fixed"))
    OUT.mkdir(exist_ok=True,parents=True)
    panels = select(reader.tokenizer)
    write(OUT/"sources.json", {k:[r["id"] for r in v] for k,v in panels.items()})
    for split,rows in panels.items():
        records = []
        for row in rows:
            record = {k:row[k] for k in ("id","title")}
            for arm in ARMS:
                output = answer(reader,row["passage"],row["question"],arm)
                record[arm] = output | dict(grade=grade(output["text"],row["answers"]))
            records.append(record)
        result = metrics(records)
        write(OUT/(split+".json"),dict(fit=checksum(RELEASE/"fit.json"),summary=result,rows=records))
        print(split,result,flush=True)


if __name__ == "__main__":
    main()
