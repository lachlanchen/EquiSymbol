"""Evaluate a fixed single-line diagnostic using real and typeset development pixels."""
from collections import defaultdict
import io
from PIL import Image
import numpy as np
from rapidfuzz.distance.Levenshtein import distance

from radial.glyph_pixels import ink_field, whole_line, read_strips
from research.stream_legend import EVIDENCE,read,sha
from research.stream_optical_panel import PANEL,hash_bytes


def sources(part):
    address = PANEL/(part+".json")
    if sha(address) != read(EVIDENCE/"optical-panel.json")[part]["ledger"]:
        raise ValueError("Damaged address table")
    for row in read(address):
        data = (PANEL/"png"/(row["png"]+".png")).read_bytes()
        if hash_bytes(data) != row["png"]:
            raise ValueError("Damaged source")
        yield row,Image.open(io.BytesIO(data))


def match(label,output):
    bare=lambda s:"".join(s.split())
    return dict(raw=int(label==output),correct=int(bare(label)==bare(output)),
                error=distance(label,output),n=len(label),
                edit=distance(bare(label),bare(output)),chars=len(bare(label)))


def totals(records):
    return dict(examples=len(records),raw=sum(x["raw"] for x in records),
                exact=sum(x["correct"] for x in records),
                cer=sum(x["edit"] for x in records)/max(1,sum(x["chars"] for x in records)),
                cer_raw=sum(x["error"] for x in records)/max(1,sum(x["n"] for x in records)))


class Monitor:
    def __init__(self):
        sets=defaultdict(list)
        for row,picture in sources("dev"):
            name=row["group"]
            if name.startswith("page-"):
                continue
            if name in ("dou","illustrated","thousand","evolution-2","evolution-supplement"):
                name="weak"
            if len(sets[name])>=24:
                continue
            sets[name].append((row["label"],whole_line(ink_field(picture))))
        self.sets=sets

    def __call__(self,model,alphabet):
        model.eval()
        stats={}
        for name,pairs in self.sets.items():
            labels,regions=zip(*pairs)
            answers=read_strips(model,alphabet,regions)
            stats[name]=totals([match(s,r["text"]) for s,r in zip(labels,answers)])
        model.train()
        return stats
