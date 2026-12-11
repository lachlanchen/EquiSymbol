"""Paired article uncertainty and sensitivity to the numeric output format."""
import json
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np

from research.chat_assets import checksum
from research.vision_data import atom
from research.vision_retention_data import PUBLIC, comparison, numeric, panel


def last_numeric(text, target):
    tokens = re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", unicodedata.normalize("NFKC",text))
    return bool(tokens) and Decimal(tokens[-1].replace(",","")) == Decimal(target)


def main():
    src = PUBLIC/"result.json"
    sealed = json.loads(src.read_text())
    inputs, _ = panel()
    data = {}
    for label in ("original","book","half"):
        path = PUBLIC/(label+".json")
        if checksum(path) != sealed["files"][path.name]:
            raise ValueError("Generation receipt changed")
        raw = json.loads(path.read_text())["rows"]
        if len(raw) != len(inputs):
            raise ValueError("Changed roster")
        fields = ("id","family","split","task","lang")
        stats = defaultdict(lambda:defaultdict(list))
        for r, item in zip(raw, inputs):
            if any(r[k] != item[k] for k in fields):
                raise ValueError("Different prompt order")
            text = r["output"]["text"]
            if r["task"] == "xquad":
                f1, exact = comparison(text,item["answers"],r["lang"])
                if (f1,exact) != (r["f1"],r["exact"]):
                    raise ValueError("Span score differs")
                stats[r["split"]]["article:"+r["family"]].append(f1)
            else:
                if numeric(text,item["answers"]) != r["exact"]:
                    raise ValueError("Whole numeric score differs")
                stats[r["split"]]["number:"+r["id"]].append(last_numeric(text,item["answers"][0]))
        data[label]=stats
    comparisons={}
    for split in ("dev","test"):
        articles=sorted(k for k in data["original"][split] if k.startswith("article:"))
        if len(articles) != 24:
            raise ValueError("Expected 24 aligned articles")
        delta=np.array([np.mean(data["book"][split][k])-np.mean(data["original"][split][k]) for k in articles])
        rng=np.random.Generator(np.random.PCG64(20261211))
        differences=rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
        comparisons[split]=dict(articles=len(articles),f1_delta=delta.mean(),
            paired_interval=np.quantile(differences,[.025,.975]).tolist(),last_number_both={
                label:sum(all(v) for k,v in s[split].items() if k.startswith("number:")) for label,s in data.items()})
    atom(PUBLIC/"paired-articles.json",dict(retention=checksum(src),code=checksum(Path(__file__)),
        comparisons=comparisons,scope="Exploratory paired resampling of the bilingual article. Last numeric literal is a format sensitivity; the registered decision uses the complete answer."))
    print(json.dumps(comparisons,ensure_ascii=False))


if __name__ == "__main__":
    main()
