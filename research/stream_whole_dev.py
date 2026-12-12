"""A complete development comparison with the single-band model on every input."""
from collections import defaultdict
from pathlib import Path
import re
import json
import time
import cv2
import torch
import gzip
from safetensors.torch import load_file
from radial.glyph_line import GlyphLine
from radial.glyph_pixels import read_strips,whole_line,ink_field
from research.stream_legend import BANK,EVIDENCE,ROOT,sha,read,write
from research.stream_probe import match,sources,totals


def assess(rows):
    groups=defaultdict(list)
    for r in rows:
        g=r["group"]
        counts=match(r["label"],r["text"])
        groups[g].append(counts)
        if g in ("font-en","font-zh","mixed","page-en","page-zh"):
            groups["all-reprints"].append(counts)
        if g in ("font-en","font-zh","mixed"):
            groups["single-reprints"].append(counts)
        if g.startswith("jin-"):
            first=re.search("[a-zA-Z]+",r["text"])
            groups[g+"-word"].append(match(r["label"],first.group(0) if first else ""))
        if r["source"]=="legacy machine":
            groups["machine"].append(counts)
    return {k:totals(g) for k,g in groups.items()}


def save(path,rows):
    with path.open("wb") as dest,gzip.GzipFile(filename="",fileobj=dest,mode="wb",mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n").encode())
    return sha(path)


def run(which):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    record=read(ROOT/which/"fit.json")
    path=ROOT/which/"model.safetensors"
    assert record["weights"]==sha(path)
    alphabet=read(BANK/"alphabet.json")["alphabet"]
    opt=GlyphLine()
    opt.load_state_dict(load_file(str(path)))
    opt.eval()
    inputs=[(r,whole_line(ink_field(pic))) for r,pic in sources("dev")]
    start=time.monotonic()
    replies=read_strips(opt,alphabet,[v for _,v in inputs])
    wall=time.monotonic()-start
    rows=[{**a,**b} for (a,_),b in zip(inputs,replies,strict=True)]
    digest=save(ROOT/which/"whole-dev.jsonl.gz",rows)
    summary=assess(rows)
    write(EVIDENCE/(which+"-whole-dev.json"),dict(implementation=sha(Path(__file__)),
        model=sha(path),source=sha(EVIDENCE/"optical-panel.json"),raw=digest,results=summary,
        seconds=wall))
    print(which,len(rows),round(wall,2),digest)
    for k,v in summary.items():
        print(k,v["raw"],v["exact"],v["examples"],round(v["cer"],5))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
