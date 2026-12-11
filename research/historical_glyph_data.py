"""Freeze the historical specimens before any neural fit."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from opencc import OpenCC
from radial.historical_glyph import STAGES, FONT, font, modern, target_ink
from research.chat_assets import checksum
from research.vision_paths import ilm_root

WORK = Path(".local/multimodal/historical-glyph")
PUBLIC = Path("evidence/multimodal/historical-glyph")
SEED = "equihistory-20261211/"


def rank(s):
    return hashlib.sha256((SEED+s).encode()).hexdigest()


def source(stage):
    return ilm_root()/"datasets/ilm_etym/glyphs"/("evobc_"+stage+".parquet")


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    PUBLIC.mkdir(exist_ok=True, parents=True)
    cc = OpenCC("t2s")
    table = defaultdict(lambda: defaultdict(dict))
    pins = {}
    for st, stage in enumerate(STAGES):
        path = source(stage)
        pins[stage] = checksum(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            for r in batch.to_pylist():
                c = r["char"]
                if len(c)!=1 or ord(c) not in font()[1]:
                    continue
                x = target_ink(r["bits"])
                if not 12 <= int(x.sum()) <= 860:
                    continue
                packed = np.packbits(x).tobytes()
                key = hashlib.sha256(packed).hexdigest()
                table[c][st].setdefault(key,(r["glyph_id"], packed))
    families = defaultdict(list)
    for c, stages in table.items():
        if sum(len(v)>=2 for v in stages.values())>=2:
            families[cc.convert(c)].append(c)
    heads = [min(families[f],key=rank) for f in sorted(families,key=rank)[:1152]]
    seen = set(heads[128:])
    reserve = {}
    excluded = set()
    for c in heads:
        for st, data in sorted(table[c].items()):
            if len(data)>=2:
                key = min(data,key=rank)
                excluded.add(key)
                reserve[c,st] = key
    rows, fresh, reference, inputs = [], [], [], []
    for c in heads:
        group = []
        for st, data in sorted(table[c].items()):
            if (c,st) not in reserve:
                continue
            key = reserve[c,st]
            keys = sorted(set(data)-excluded,key=rank)[:24]
            if not keys:
                continue
            a = np.stack([np.frombuffer(data[k][1],np.uint8) for k in keys])
            x = np.unpackbits(a,axis=1).astype('float32')
            # Actual central specimen, highest average soft Dice on other TRAIN alternatives.
            area=x.sum(1)
            score=(2*(x@x.T)/(area[:,None]+area[None,:])).mean(1)
            rep=keys[int(score.argmax())]
            group.append((st,key,rep))
        if len(group)<2:
            continue
        for st,key,rep in group:
            data = table[c][st]
            is_train = c in seen
            fresh.append(np.frombuffer(data[key][1],np.uint8))
            reference.append(np.frombuffer(data[rep][1],np.uint8) if is_train else np.zeros(128,np.uint8))
            inputs.append(modern(c))
            rows.append(dict(head=c,stage=st,fit=is_train,held_id=data[key][0],held_sha=key,
                          fit_id=data[rep][0] if is_train else None,fit_sha=rep if is_train else None))
    assert not ({r["fit_sha"] for r in rows} & excluded)
    np.savez_compressed(WORK/"data.npz",inputs=inputs,targets=reference,held=fresh)
    (PUBLIC/"rows.json").write_text(json.dumps(rows,ensure_ascii=False,separators=(",",":")))
    (PUBLIC/"reservation.json").write_text(json.dumps(dict(sources=pins,font=checksum(FONT),
        rows=checksum(PUBLIC/"rows.json"),data=checksum(WORK/"data.npz"),
        families={s:len({r["head"] for r in rows if r["fit"]==v}) for s,v in (("seen",True),("novel",False))},
        samples={s:sum(r["fit"]==v for r in rows) for s,v in (("seen",True),("novel",False))}),indent=2))
    print((PUBLIC/"reservation.json").read_text(),flush=True)


if __name__=="__main__":
    prepare()
