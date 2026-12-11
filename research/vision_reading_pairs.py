"""Compare both-order reading on the same 64 bilingual source questions."""
import json
from pathlib import Path
from statistics import mean

import numpy as np
from research.chat_assets import checksum
from research.vision_data import atom

PUBLIC=Path("evidence/multimodal/transfer")
LANGS=("eng_Latn","zho_Hans")


def scores(rows):
    pairs={}
    for r in rows:
        k=(r["url"],r["number"])
        both=(r["picks"]==[r["gold"],3-r["gold"]])
        if r["both"]!=both or r["lang"] in pairs.setdefault(k,{}):
            raise ValueError("Repeated question or inconsistent option order")
        pairs[k][r["lang"]]=int(both)
    if len(pairs)!=64 or any(set(v)!=set(LANGS) for v in pairs.values()):
        raise ValueError("Incomplete bilingual pairs")
    return pairs


def main():
    metadata=json.loads((PUBLIC/"result.json").read_text())["models"]
    data={}
    for mode,meta in metadata.items():
        p=PUBLIC/(meta.get("same_as",mode)+".json")
        if checksum(p)!=meta["record"]:
            raise ValueError("Original reading output changed")
        data[mode]=scores(json.loads(p.read_text())["reading"])
    results={}
    for mode,source in data.items():
        refs=data["original"]
        if set(refs)!=set(source):
            raise ValueError("Source rosters differ")
        delta=np.array([[source[k][lang]-refs[k][lang] for lang in LANGS] for k in sorted(refs)])
        indices=np.random.default_rng(20261211).integers(0,len(delta),(10000,len(delta)))
        estimates=delta[indices].mean(axis=1)
        def summarize(vals,means):
            return dict(delta=float(vals.mean()),interval=np.quantile(means,[.025,.975]).tolist(),
                        gains=int((vals>0).sum()),losses=int((vals<0).sum()))
        out={lang:summarize(delta[:,i],estimates[:,i]) for i,lang in enumerate(LANGS)}
        out["bilingual"]=summarize(delta.mean(axis=1),estimates.mean(axis=1))
        results[mode]=out
    atom(PUBLIC/"paired-reading.json",dict(source=checksum(PUBLIC/"result.json"),seed=20261211,
        replicates=10000,unit="bilingual article URL and question number; English and Chinese kept together",results=results))


if __name__=="__main__":
    main()
