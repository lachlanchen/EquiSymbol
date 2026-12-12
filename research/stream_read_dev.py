"""Use the complete image model on all development pages without supplying any hints."""
import argparse
from collections import Counter
import cv2
import numpy as np
from pathlib import Path
import time
import torch
from safetensors.torch import load_file
from radial.stream_vision import Bands,GlyphLine,StreamCodec,StreamVision
from research.stream_legend import ROOT,EVIDENCE,BANK,ASSETS,sha,read,write
from research.stream_probe import sources
from research.stream_whole_dev import assess,save


def restore(choice,orientation=False):
    layout,line=Bands(),GlyphLine()
    pins={x:sha(x) for x in ["radial/stream_vision.py","radial/glyph_pixels.py","radial/glyph_layout.py",
        "radial/glyph_line.py","radial/glyph_page.py","radial/stream_codec.py","research/stream_probe.py",
        "research/stream_whole_dev.py","research/stream_read_dev.py","evidence/stream-v1/optical-panel.json"]}
    for head,kind in [(layout,"layout"),(line,choice)]:
        path=ROOT/kind/"model.safetensors"
        assert sha(path)==read(ROOT/kind/"fit.json")["weights"]
        head.load_state_dict(load_file(str(path)))
        pins[kind]=sha(path)
    pins["legend"]=sha(BANK/"alphabet.json")
    assert pins["legend"]==read(EVIDENCE/"legend.json")["files"]["alphabet.json"]
    codec=StreamCodec.load(ASSETS/"bytes.json")
    pins["codec"]=codec.sha
    compass=None
    if orientation:
        from radial.glyph_orientation import Compass
        compass=Compass()
        path=ROOT/"orientation"/"model.safetensors"
        assert sha(path)==read(ROOT/"orientation"/"fit.json")["weights"]
        compass.load_state_dict(load_file(str(path)))
        pins["orientation"]=sha(path)
        for name in ("radial/glyph_columns.py","radial/glyph_orientation.py"):
            pins[name]=sha(name)
    return StreamVision(layout,line,read(BANK/"alphabet.json")["alphabet"],codec,compass).eval(),pins


def evaluate(choice,version):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model,pins=restore(choice,version.startswith("orient"))
    tag=choice+"-"+version
    if (ROOT/(tag+".jsonl.gz")).exists():
        raise FileExistsError(tag)
    rows=[]
    times=[]
    for i,(record,image) in enumerate(sources("dev")):
        t=time.perf_counter()
        answer=model(image)
        times.append(time.perf_counter()-t)
        assert model(answer.text).ids==answer.ids
        assert model({"ids":answer.ids}).text==answer.text
        assert model({"codepoints":list(map(ord,answer.text))}).ids==answer.ids
        row={**record,**answer.payload(),"source":record["source"],"seconds":times[-1]}
        rows.append(row)
    key=save(ROOT/(tag+".jsonl.gz"),rows)
    result=assess(rows)
    for k,rec in result.items():
        g=[r for r in rows if r["group"]==k]
        if g:
            rec["rows"]=dict(Counter(len(r["rows"]) for r in g))
        print(k,rec["raw"],rec["exact"],rec["examples"],round(rec["cer"],4),rec.get("rows"))
    stats=dict(model=choice,version=version,pins=pins,inputs=len(rows),raw=key,
               seconds=sum(times),p50=float(np.median(times)),p95=float(np.quantile(times,.95)),
               results=result,replay=len(rows))
    write(EVIDENCE/(tag+".json"),stats)
    print("dev",key,len(rows),stats["seconds"],flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("choice",choices=("line","continued"))
    args.add_argument("version")
    options=args.parse_args()
    evaluate(options.choice,options.version)
