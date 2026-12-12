"""Source-only scoring of page rotation and vertical flow, plus transcription."""
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
from research.stream_legend import ROOT,EVIDENCE,write,sha
from research.stream_page_dev import inference
from research.stream_read_dev import restore
import json
import gzip


def run(tag):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net,pins=restore("continued",True)
    pins["scorer"]=sha(Path(__file__))
    pins["page_runner"]=sha("research/stream_page_dev.py")
    src="pages-dev-"+tag
    result=inference(net,"dev","typeset",src)
    table=Counter()
    for a in map(json.loads,gzip.open(ROOT/(src+"-typeset.jsonl.gz"))):
        y=a["orientation"]
        target=(1,3,2)[a["index"]%3] if a["effect"]=="turned" else 0
        table["angle"]+=int(y["turns"]==target)
        table["flow"]+=int(y["vertical"]==(a["layout"]=="vertical"))
        table["both"]+=int(y["turns"]==target and y["vertical"]==(a["layout"]=="vertical"))
    print("orientation",table)
    write(EVIDENCE/(src+".json"),dict(typeset=result,orientation=dict(table),pins=pins))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
