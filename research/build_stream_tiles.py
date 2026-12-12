"""Compile a glyph surface from training type and openly licensed fonts."""
from collections import Counter
from pathlib import Path
import os
import shutil
import time
import unicodedata
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image,ImageFont,ImageDraw

from radial.stream_raster import Tiles,MODE,SIZE,special,pack
from research.stream_legend import ASSETS,EVIDENCE,FONTROOT,CJK,read,write,sha

HERE=ASSETS/'tiles'
OUT=EVIDENCE/'tiles'
PLAN=EVIDENCE/'tiles-plan.md'
FACES=(CJK[0],CJK[7])
PUBLIC_ALPHABET=ASSETS/'alphabet.json'


def vocabulary():
    # Extend the optical alphabet through the rest of CJK Extension A and
    # the Kangxi radicals. Neither calibration labels nor held text are used.
    trained=read(PUBLIC_ALPHABET)['alphabet']
    extra=''.join(chr(i) for a,b in ((0x3400,0x4dc0),(0x2e80,0x2fe0),
                         (0xa1,0x250),(0x3000,0x3040),(0x3040,0x3100)) for i in range(a,b)
                         if unicodedata.category(chr(i))[0] in 'LPSN')
    return ''.join(dict.fromkeys(trained+extra))


def face_info(f):
    path=FONTROOT/f[0]
    font=TTFont(str(path),fontNumber=f[1],lazy=True)
    try:
        available={key for key,name in font.getBestCmap().items() if font.getGlyphID(name)>0}
    finally:
        font.close()
    return available,ImageFont.truetype(str(path),26,index=f[1],layout_engine=ImageFont.Layout.BASIC)


def tile(font,c):
    left,top,right,bottom=font.getbbox(c,anchor='ls')
    w=right-left
    if w<=0 or w>28 or bottom-top>28:
        return None
    baseline=max(2-top,min(30-bottom,25))
    bitmap=Image.new('L',(SIZE,SIZE),255)
    ImageDraw.Draw(bitmap).text(((SIZE-w)//2-left,baseline),c,anchor='ls',font=font,fill=0)
    rendered=(((np.asarray(bitmap).astype(np.uint16)+42)//85)*85).astype(np.uint8)
    if (rendered==255).all() or rendered[1,1]!=255:
        return None
    return pack(rendered).tobytes()


def compile_tiles():
    t=time.monotonic()
    if (HERE/'manifest.json').exists():
        raise FileExistsError(HERE)
    HERE.mkdir(parents=True,exist_ok=True)
    notices={}
    for pkg in ('fonts-hanazono','fonts-noto-cjk'):
        source=Path('/usr/share/doc')/pkg/'copyright'
        notice=HERE/(pkg+'.LICENSE.txt')
        shutil.copyfile(source,notice)
        notices[notice.name]=sha(source)
    specs=read(EVIDENCE/'legend.json')
    info=[r for r in specs['fonts'] if (r['file'],r['face']) in FACES]
    assert all(sha(FONTROOT/r['file'])==r['sha256'] for r in info) and len(info)==len(FACES)
    fonts=[face_info(f) for f in FACES]
    seen={pack(t).tobytes():c for c,t in special().items()}
    saved=[]
    palette=[]
    counts=Counter()
    collisions=[]
    skipped=[]
    for i,c in enumerate(vocabulary()):
        if c in special():
            continue
        for ix,(letters,font) in enumerate(fonts):
            if ord(c) in letters and (value:=tile(font,c)) is not None:
                if value in seen:
                    collisions.append((c,seen[value]))
                    break
                seen[value]=c
                counts[FACES[ix][0]]+=1
                saved.append(c)
                palette.append(value)
                break
        else:
            skipped.append(c)
        if i and i%5000==0:
            print(i,len(palette),round(time.monotonic()-t,2),flush=True)
    data=b''.join(palette)
    binary=HERE/'palette.bin'
    binary.write_bytes(data)
    doc=HERE/'manifest.json'
    write(doc,dict(format=MODE,alphabet=''.join(saved),sha256=sha(binary),
                   faces=[{k:v for k,v in f.items() if k!='fallbacks'} for f in info],notices=notices))
    n=doc.stat().st_size+binary.stat().st_size
    assert n<8*1024**2
    palette=Tiles.load(HERE,expected=sha(doc))
    original=read(PUBLIC_ALPHABET)['alphabet']
    assert len(set(original))==22528
    v=vocabulary()
    for i in range(0,len(v),1024):
        value=v[i:i+1024]
        assert palette.read(palette.render(value).png)==value
    report=OUT/'inventory.json'
    write(report,dict(bytes=n,palette=sha(binary),manifest=sha(doc),optical=len(original),
           optical_drawn=sum(c in palette.table for c in original),total=len(v),
           drawn=len(saved)+1,counts=counts,absent=skipped,collisions=collisions,
           inputs={str(p):sha(p) for p in (PUBLIC_ALPHABET,EVIDENCE/'legend.json',PLAN,
                     'radial/stream_raster.py','research/build_stream_tiles.py')},
           seconds=time.monotonic()-t,run=os.getenv('INVOCATION_ID')))
    print('inventory',sha(report),n,counts,len(collisions),len(skipped),flush=True)


if __name__=='__main__':
    compile_tiles()
