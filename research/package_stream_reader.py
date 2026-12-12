"""Assemble the verified, self-contained OCR assets and exercise a first complete page pass."""
from pathlib import Path
import os
import time

import cv2
import torch

from radial.stream_reader import GlyphReader
from research.stream_legend import ASSETS,ROOT,BANK,EVIDENCE,sha,read,write
from research.stream_page_dev import inference

STATES={'layout':'layout','line':'continued','compass':'orientation'}
FROZEN=('stream_reader','stream_vision','glyph_sign','glyph_line','glyph_page','glyph_layout',
        'glyph_columns','glyph_pixels','glyph_orientation','stream_codec')


def stage(source,file,expected):
    if sha(source)!=expected:
        raise ValueError('Input changed')
    if file.exists():
        if sha(file)!=expected:
            raise FileExistsError(file)
    else:
        os.link(source,file)
    return expected


def pack():
    result=read(EVIDENCE/'adaptive-early.json')
    assert result['passed']
    assert all(v['text']==v['direction']==v['flow']==0 for v in (result['diff'],result['full']))
    assert all(sha(f)==h for f,h in result['conditions'].items() if '/' in f)
    manifest=ASSETS/'vision.json'
    if manifest.exists():
        raise FileExistsError(manifest)
    h={'bytes.json':sha(ASSETS/'bytes.json')}
    assert h['bytes.json']==result['conditions']['codec']
    h['alphabet.json']=stage(BANK/'alphabet.json',ASSETS/'alphabet.json',result['conditions']['legend'])
    size={}
    for name,studio in STATES.items():
        source=ROOT/studio/'model.safetensors'
        file=name+'.safetensors'
        h[file]=stage(source,ASSETS/file,result['conditions'][studio])
        assert h[file]==read(source.parent/'fit.json')['weights']
        size[name]=(ASSETS/file).stat().st_size
    model_info=read(EVIDENCE/'vocabulary.json')
    assert model_info['sha256']==h['bytes.json']
    bindings={p:sha(p) for p in ('radial/'+s+'.py' for s in FROZEN)}
    meta=dict(version=1,sha256=h,quick=True,fold=True,model_bytes=size,
          source=bindings,decision=sha(EVIDENCE/'adaptive-early.json'))
    write(manifest,meta)
    print(sha(manifest),sum(size.values()),flush=True)


def exercise():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    manifest=read(ASSETS/'vision.json')
    assert all(sha(p)==v for p,v in manifest['source'].items())
    start=time.perf_counter()
    model=GlyphReader.load(ASSETS)
    restore=time.perf_counter()-start
    out=inference(model,'dev','original','deployed-ink-dev')
    report=dict(manifest=sha(ASSETS/'vision.json'),code=sha(__file__),page_score=sha('research/stream_page_dev.py'),
          restore=restore,pages=out,served_parameters=sum(w.numel() for w in model.parameters()),
          bytes=sum((ASSETS/p).stat().st_size for p in manifest['sha256']))
    write(EVIDENCE/'deployed-ink-dev.json',report)
    print('complete',sha(EVIDENCE/'deployed-ink-dev.json'),flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--exercise']:
        exercise()
    else:
        pack()
