"""Audit fresh development page decoding without a recognition model."""
from collections import Counter
from pathlib import Path
import os
import time

import numpy as np
import cv2

from radial.stream_atlas import normalize,luminance
from radial.stream_folio import Folio
from radial.stream_hand_reader import Sheet
from radial.stream_hand_page import Interval,Splitter
from research.train_stream_hand_page import WEIGHT,REPORT,snapshot
from research.stream_hand_layout import MODES,hull,pages,background,PIN
from research.stream_alphabets import OUT,read,sha,write

GAP_PIN='8419fc055cbda0ceab2120f722307e99546d40363ebfb25f8b06cf0e8f25137f'
AUDIT=OUT/'geometry-check.json'


def crops():
    count=Counter()
    for alpha,_,group in background(PIN,'dev'):
        for gray in group:
            x,y,b,r=hull(gray)
            crop=gray[y:r,x:b]
            ideal=normalize(gray)
            raw=normalize(crop)
            fixed=normalize(np.pad(crop,1,constant_values=255))
            count.update({'n':1,'uncorrected_blank':int(not raw.any()),
                   'uncorrected_wrong':int(not np.array_equal(ideal,raw)),
                   'corrected_blank':int(not fixed.any()),
                   'corrected_wrong':int(not np.array_equal(ideal,fixed))})
    return dict(count)


def main():
    if sha(REPORT)!=GAP_PIN or read(REPORT)['pins']!=snapshot() or AUDIT.exists():
        raise ValueError('Mismatched development decision')
    saved=read(REPORT)
    splitter=Splitter.load(WEIGHT,expected=saved['file'])
    summary=crops()
    start=time.monotonic()
    totals={k:Counter() for k in MODES}
    for key,example in pages('dev'):
        source=example.photo
        extracted=Sheet.read(source,splitter)
        raw=extracted.original
        simple=splitter(source)
        assert simple==raw
        view=Sheet.read(raw.framed(),splitter)
        assert raw.fingerprint==view.original.fingerprint
        assert extracted.optical.fingerprint==view.optical.fingerprint
        z=totals[key]
        positions=[]
        for c,hidden in zip(raw.cells,extracted.optical.cells):
            assert source.crop(c.box).convert('RGBA').tobytes()==c.rgba
            assert normalize(luminance(hidden)).any()
            positions.append(Interval(c.box,c.line))
        hits=sum(i>=0 for i in example.align(positions))
        z.update(pages=1,original=len(example.ink),exact_pages=int(tuple(positions)==example.ink),
                hit=hits,extra=len(raw)-hits,with_line=sum(i>=0 for i in example.align(positions,True)))
    if saved['deploy']['results']!=totals:
        raise ArithmeticError('Deployed decision mismatch')
    write(AUDIT,dict(decision=GAP_PIN,polarity=summary,verified=totals,invocation=os.environ.get('INVOCATION_ID'),
          pins={str(p):sha(p) for p in [Path(__file__),Path('radial/stream_hand_reader.py'),
                        Path('tests/test_stream_hand_reader.py')]},page_seconds=time.monotonic()-start))
    print(sha(AUDIT),summary,totals)


if __name__=='__main__':
    cv2.setNumThreads(1)
    main()
