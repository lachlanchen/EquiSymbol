"""Unmarked whole-page inputs for display glyph location."""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import os
from pathlib import Path
import resource
import time

import fitz
from PIL import Image
from research.stream_legend import ROOT,EVIDENCE,sha,read,write
from research.stream_optical_panel import PDF,NATIVE,encode
from research.stream_line_data import split

PUBLIC=EVIDENCE/'book-plates'
PRIVATE=ROOT/'book-plates'
POLICY=PUBLIC/'source-plan.md'
RESERVATION=PUBLIC/'sources.json'
PAGES=ROOT/'pages'
SPLITS=('test','dev','fit')
WINDOW={'evolution-2':(22,512,[89,192]),'evolution-supplement':(600,1040,[848]),
        'thousand':(42,590,[89,216]),'dou':(25,500,[89,276])}
BOOKS=tuple(WINDOW)
SIZE=1100
SAMPLES=dict(fit=32,dev=8,test=12)


def hashed(data):
    return hashlib.sha256(data).hexdigest()


def signature(page):
    return hashed(str(page.size).encode()+b'\x00'+page.tobytes())


def bind():
    return {str(p):sha(p) for p in (Path('research/stream_plate_sources.py'),
         Path('research/stream_optical_panel.py'),Path('research/stream_line_data.py'),
         EVIDENCE/'pages.json',EVIDENCE/'optical-panel.json',POLICY)}


def past(part):
    p=PAGES/(part+'.json')
    if sha(p)!=read(EVIDENCE/'pages.json')[part]['index']:
        raise ValueError('Changed page record')
    return read(p)


def existing(part):
    return {(r['book'],r['page']):r for r in past(part)['original']}


def numbers(book,part,avoid):
    lo,hi,viewed=WINDOW[book]
    def key(i):
        return ((book,i) in avoid,hashed(f'plate-scan-1/{book}/{i}'.encode()))
    choices=sorted((i for i in range(lo,hi+1) if split(i)==part),key=key)
    found=choices[:SAMPLES[part]]
    if part=='fit':
        for i in viewed:
            assert i in choices
            if i not in found:
                found.append(i)
    return found


def source(book):
    f=Path.home()/'Downloads'/PDF[book]
    if sha(f)!=read(EVIDENCE/'optical-panel.json')['files'][book]:
        raise ValueError('Changed PDF')
    return f


def draw(document,number):
    page=document[number-1]
    ratio=SIZE/page.rect.width
    pix=page.get_pixmap(matrix=fitz.Matrix(ratio,ratio),colorspace=fitz.csGRAY)
    return Image.frombytes('L',(pix.width,pix.height),pix.samples)


def available(r):
    a=PAGES/'images'/(r['png']+'.png')
    return a if r['earlier'] else PRIVATE/'inputs'/a.name


def acquire(r):
    data=available(r).read_bytes()
    if hashed(data)!=r['png']:
        raise ValueError('Wrong original page')
    with Image.open(io.BytesIO(data)) as pic:
        image=pic.convert('L')
    if list(image.size)!=r['size'] or signature(image)!=r['raster']:
        raise ValueError('Unexpected scan')
    return image


def control():
    old=past('test')
    for name in NATIVE:
        pages=sorted((q for q in old['original'] if q['book']==name),key=lambda q:q['page'])
        assert len(pages)>=8
        yield from ((r,name,r['page']) for r in pages[:8])
    for i,t in enumerate(old['typeset']):
        yield t,'typeset',i


def reservation(pin):
    if not pin or sha(RESERVATION)!=pin:
        raise ValueError('Need external source pin')
    docs=read(RESERVATION)
    if docs['bindings']!=bind():
        raise ValueError('Changed source program')
    return docs


def records(part,pin):
    for record in reservation(pin)['rows'][part]:
        yield record,acquire(record)


def main():
    if RESERVATION.exists():
        raise FileExistsError('A reservation exists')
    start=time.monotonic()
    oldbind=bind()
    seen={}
    rows={}
    duplicates=[]
    totals={}
    base=PRIVATE/'inputs'
    base.mkdir(parents=True,exist_ok=True)
    withpaths={b:source(b) for b in BOOKS}
    files={b:sha(withpaths[b]) for b in BOOKS}
    for part in SPLITS:
        prev={} if part=='fit' else existing(part)
        seq=rows[part]=[]
        for b,path in withpaths.items():
            pages=numbers(b,part,prev)
            with fitz.open(path) as doc:
                for i in pages:
                    assert split(i)==part and i!=590
                    image=draw(doc,i)
                    code=signature(image)
                    name=f'{b}/{i}'
                    if code in seen:
                        duplicates.append([name,seen[code],code])
                        continue
                    seen[code]=name
                    data=encode(image)
                    key=hashed(data)
                    shared=prev.get((b,i))
                    if shared:
                        assert shared['png']==key
                    else:
                        f=base/(key+'.png')
                        if f.exists() and sha(f)!=key:
                            raise ValueError('Different record at the same address')
                        if not f.exists():
                            f.write_bytes(data)
                    item=dict(id=name,part=part,ordinal=len(seq),book=b,page=i,size=list(image.size),
                            earlier=bool(shared),png=key,raster=code)
                    assert acquire(item).tobytes()==image.tobytes()
                    seq.append(item)
        totals[part]=dict(n=len(seq),earlier=sum(x['earlier'] for x in seq),
                          books=Counter(x['book'] for x in seq))
        print(part,totals[part])
    additional=rows['control']=[]
    for meta,b,i in control():
        pic=Image.open(PAGES/'images'/(meta['png']+'.png')).convert('L')
        code=signature(pic)
        if code in seen:
            raise ValueError('A control page is also a study page')
        element=dict(id=f'{b}/{i}',part='control',ordinal=len(additional),book=b,page=i,
                   size=list(pic.size),earlier=True,png=meta['png'],raster=code)
        acquire(element)
        additional.append(element)
    assert len(additional)==204 and len({r['id'] for r in additional})==204
    totals['control']=dict(n=len(additional),books=Counter(q['book'] for q in additional),
                unique=len({r['raster'] for r in additional}))
    assert oldbind==bind()
    write(RESERVATION,dict(bindings=oldbind,documents=files,rows=rows,totals=totals,duplicates=duplicates,
           seconds=time.monotonic()-start,invocation=os.environ.get('INVOCATION_ID'),
           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('reserved',sha(RESERVATION),totals['control'])


if __name__=='__main__':
    main()
