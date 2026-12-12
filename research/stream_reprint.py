"""Training-only typeset strings and authentic training lines from the digital lexicon."""
from collections import Counter
from pathlib import Path
from functools import lru_cache
import hashlib
import random
import time

import cv2
import numpy as np
import fitz
from PIL import Image, ImageFont, ImageDraw

from research.stream_legend import BANK,ROOT,EVIDENCE,FONTROOT,CJK,LATIN,read,sha,write
from research.stream_line_data import split,L
from research.stream_optical_panel import PDF,FACES,ayto

DIR=ROOT/"type"
K=36
H,W=32,604
N=52000


@lru_cache(maxsize=128)
def font(name,index,size,advanced):
    style=ImageFont.Layout.RAQM if advanced else ImageFont.Layout.BASIC
    return ImageFont.truetype(str(FONTROOT/name),size,index=index,layout_engine=style)


def render(face,text,rng):
    size=rng.choice([18,26,31,40])
    face=font(*face,size,rng.random()<.5)
    x,y,a,z=face.getbbox(text)
    if a-x<=0 or z-y<=3:
        return None
    pic=Image.new("L",(a-x+12,z-y+12))
    ImageDraw.Draw(pic).text((6-x,6-y),text,font=face,fill=255)
    return np.asarray(pic)


def trim(pic):
    x,y,w,h=cv2.boundingRect((pic>75).astype(np.uint8))
    if not w or h<4:
        return None
    width=round(w*24/h)
    if width<4 or width>W-8:
        return None
    out=np.zeros((H,W),np.uint8)
    out[4:28,4:4+width]=cv2.resize(pic[y:y+h,x:x+w],(width,24),
                              interpolation=cv2.INTER_AREA if h>24 else cv2.INTER_CUBIC)
    return out,width+8


def training():
    start=time.monotonic()
    cv2.setNumThreads(1)
    DIR.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    rng=random.Random(554820)
    glyphs=read(BANK/"alphabet.json")["alphabet"]
    latin=tuple((n,i) for n,i in LATIN if "LiberationSansNarrow" not in n)
    for name,i in (*CJK,*latin):
        assert all(name not in v for v in FACES.values())
    codes={c:i for i,c in enumerate(glyphs)}
    ledger=read(EVIDENCE/"line-data.json")
    seen=set()
    def corpus(path):
        if sha(L/path)!=ledger["files"][path]:
            raise ValueError(path)
        array=np.memmap(L/path,mode="r",dtype=np.uint16)
        def draw(minimum,maximum):
            s=rng.randrange(len(array)-maximum)
            return "".join(glyphs[j] for j in array[s:s+rng.randint(minimum,maximum)]).strip()
        return draw
    zh,en=corpus("chinese.u16"),corpus("english.u16")
    pc=np.zeros((N,K+2),np.uint16)
    files={}
    descriptors=hashlib.sha256()
    def store(text,raw,origin,kind):
        if len(text)<2 or len(text)>K or text in seen or raw is None:
            return False
        patch=trim(raw)
        if patch is None:
            return False
        arr,width=patch
        if width<6*len(text)+4:
            return False
        slot=len(seen)
        values=[codes[x] for x in text]
        seen.add(text)
        pc[slot,:len(text)+2]=[width,len(text),*values]
        images.write(arr.tobytes())
        descriptors.update((repr(origin)+"\n").encode())
        counts[kind]+=1
        return True
    with (DIR/"pixels.bin").open("wb") as images:
        path=Path.home()/"Downloads"/PDF["ayto"]
        files["ayto"]=sha(path)
        if files["ayto"]!=read(EVIDENCE/"optical-panel.json")["files"]["ayto"]:
            raise ValueError("Wrong digital book")
        with fitz.open(path) as doc:
            lines=ayto(doc,"fit")
            rng.shuffle(lines)
            lines=sorted(lines[:12500])
            for page,box,text,index in lines:
                assert split(page)=="fit"
                if len(text)>K:
                    continue
                data=doc[page-1].get_pixmap(matrix=fitz.Matrix(3,3),clip=fitz.Rect(box),
                                              colorspace=fitz.csGRAY)
                pixels=255-np.frombuffer(data.samples,np.uint8).reshape(data.height,data.width)
                store(text,pixels,(page,index),"digital")
        print("digital",counts,flush=True)
        # Some Chinese fonts only contain a fraction of the full Han block.
        # Validate each selected font against its cmap, even after atlas fallback.
        from fontTools.ttLib import TTFont
        valid={}
        for name,i in (*CJK,*latin):
            with TTFont(str(FONTROOT/name),fontNumber=i,lazy=True) as ff:
                valid[(name,i)]=set(ff.getBestCmap())
            files[name]=sha(FONTROOT/name)
        cjk_with_latin=[face for face in CJK if set(range(32,127))<=valid[face]]
        while len(seen)<N:
            r=rng.random()
            if r<.52:
                a=zh(2,12)
                b=en(4,21)
                mark=rng.choice([" ",": "," - ","，","", "（"," / "])
                word=(a+mark+b if rng.random()<.5 else b+mark+a).strip()
                face=rng.choice(cjk_with_latin)
                kind="mixed"
            elif r<.82:
                word=en(4,34)
                face=rng.choice(latin if rng.random()<.58 else cjk_with_latin)
                kind="latin"
            else:
                word=zh(4,23)
                face=rng.choice(CJK)
                kind="han"
            if not 2<=len(word)<=K or any(c not in codes or ord(c) not in valid[face] for c in word):
                continue
            saved=store(word,render(face,word,rng),face,kind)
            if saved and len(seen)%10000==0:
                print(len(seen),dict(counts),round(time.monotonic()-start,1),flush=True)
    np.save(DIR/"labels.npy",pc)
    assert (DIR/"pixels.bin").stat().st_size==len(seen)*H*W
    write(EVIDENCE/"type-data.json",dict(code=sha(Path(__file__)),protocol=sha(EVIDENCE/"typography-plan.md"),
        inputs=files,corpus=sha(EVIDENCE/"line-data.json"),origins=descriptors.hexdigest(),
        records=dict(counts),n=len(seen),shape=[H,W],glyphs=int(pc[:,1].sum()),
        files={v:sha(DIR/v) for v in ["labels.npy","pixels.bin"]},seconds=time.monotonic()-start))
    print("closed",counts,sha(EVIDENCE/"type-data.json"))


if __name__=="__main__":
    training()
