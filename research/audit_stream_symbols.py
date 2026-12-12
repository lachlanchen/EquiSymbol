"""Exhaust the 16,384-symbol geometry and test reinjection at the decoding boundary."""
import gzip
import hashlib
from pathlib import Path
import time

import numpy as np
import orjson
import torch

from radial.stream_input import Input
from radial.stream_symbols import (V,SIZE,BYTES,codewords,correlate,encode,decode,packet,unpack)
from research.stream_legend import ROOT,EVIDENCE,sha,read,write,ASSETS


def examine():
    torch.set_num_threads(1)
    start=time.perf_counter()
    full=hashlib.sha256()
    for i in range(0,V,32):
        positions=list(range(i,i+32))
        x=codewords(positions)
        assert (x.sum(1)==V).all()
        s=correlate(x)
        assert (s[np.arange(len(x)),positions]==SIZE).all()
        assert np.count_nonzero(s)==len(x)
        full.update(np.packbits(x,axis=1))
    geo=time.perf_counter()-start
    print('uniform',V,SIZE,full.hexdigest(),geo,flush=True)
    m=Input.load()
    source=read(EVIDENCE/'adaptive-early.json')
    checks={}
    for n,f in [('lines','adaptive-early'),('layouts','adaptive-early-typeset')]:
        path=ROOT/(f+'.jsonl.gz')
        assert sha(path)==source[n]['raw']
        letters=0
        turns=0
        count=0
        hashes=hashlib.sha256()
        recovered=0
        packed=0
        longest=0
        tx=rx=0.
        with gzip.open(path) as fp:
            for j,r in enumerate(map(orjson.loads,fp)):
                text=r['text']
                direct=m(text)
                assert direct.ids==tuple(r['ids'])==m({'ids':r['ids']}).ids
                assert text==m({'codepoints':r['codepoints']}).text
                t=time.perf_counter()
                code=encode(direct.ids)
                tx+=time.perf_counter()-t
                hashes.update(code)
                t=time.perf_counter()
                replay=decode(code)
                rx+=time.perf_counter()-t
                assert replay.ids==direct.ids and not sum(replay.changes)
                packed+=len(code)
                assert m.output(replay.ids).text==text
                longest=max(longest,len(direct.ids))
                if j%8==0:
                    x=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,SIZE)
                    dist=V//2-1
                    stride=2*j+1
                    # Odd stride permutes residues modulo a power of two.
                    idx=(7+j+np.arange(dist)*stride)%SIZE
                    assert len(np.unique(idx))==dist
                    x[:,idx]^=1
                    r1=decode(np.packbits(x).tobytes())
                    assert r1.ids==direct.ids and all(x==dist for x in r1.changes)
                    recovered+=len(r1.ids)
                count+=1
                letters+=len(text)
                turns+=len(direct.ids)
        checks[n]=dict(streams=count,glyphs=letters,tokens=turns,largest=longest,
                  packet_bytes=packed,checksum=hashes.hexdigest(),at_radius=recovered,flips=V//2-1,
                  encoded_s=tx,decoded_s=rx)
        print(n,checks[n],flush=True)
    report=dict(bindings={str(f):sha(f) for f in (EVIDENCE/'adaptive-early.json',ASSETS/'vision.json',
              Path(__file__),'radial/stream_symbols.py','radial/stream_input.py','radial/stream_codec.py')},
              rows=V,bits=SIZE,positive=V,correlations=V**2,diagonal=SIZE,off_diagonal_max_abs=0,
              nearest_distance=V,all_words=full.hexdigest(),geometry_seconds=geo,checks=checks,
              seconds=time.perf_counter()-start)
    write(EVIDENCE/'equidistance.json',report)
    print('complete',sha(EVIDENCE/'equidistance.json'))


if __name__=='__main__':
    examine()
