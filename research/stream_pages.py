"""Create whole-page measurements from the original private book and typeface fixtures."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import io
import math

import fitz
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

from research.stream_legend import ROOT,EVIDENCE,read,write,sha,FONTROOT
from research.stream_optical_panel import PANEL,PDF,NATIVE,SCANS,FACES,encode,hash_bytes
from research.stream_line_data import split

PAGES=ROOT/"pages"
PUBLIC=EVIDENCE/"pages.json"


def originals(rows,part):
    assets=read(EVIDENCE/"optical-panel.json")["files"]
    for book in NATIVE+SCANS:
        page_rows=defaultdict(list)
        for row in rows:
            if row["group"]==book:
                page_rows[row["loc"]["page"]].append(row)
        path=Path.home()/"Downloads"/PDF[book]
        assert sha(path)==assets[book]
        with fitz.open(path) as doc:
            for num,group in sorted(page_rows.items()):
                assert split(num)==part and (book,num)!=("evolution-supplement",590)
                page=doc[num-1]
                scale=(1600 if book in NATIVE else 1100)/page.rect.width
                pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),colorspace=fitz.csGRAY)
                im=Image.frombytes("L",(pix.width,pix.height),pix.samples)
                anchors=[]
                for example in group:
                    box=np.array(example["loc"]["box"],float)
                    if book=="ayto":
                        box*=scale
                    extent=np.array([pix.width,pix.height]*2)
                    if not book.startswith("jin-"):
                        box/=extent
                    if np.any(box<-.01) or np.any(box>1.01):
                        raise ValueError((num,box))
                    anchors.append(dict(key=example["png"],text=example["label"],box=box.tolist()))
                yield dict(book=book,page=num,anchors=anchors),im


def blocks(lines,face,vertical,index):
    size=30
    font=ImageFont.truetype(str(face),size)
    if vertical:
        gap=45
        canvas=Image.new("L",(4*gap+38,37+36*max(map(len,lines))),245)
        draw=ImageDraw.Draw(canvas)
        for c,text in enumerate(lines):
            for j,g in enumerate(text):
                draw.text((canvas.width-42-c*gap,34+36*j),g,anchor="mm",fill=14,font=font)
    else:
        w=math.ceil(max(font.getlength(x) for x in lines))
        canvas=Image.new("L",(w*2+132,140),245)
        pen=ImageDraw.Draw(canvas)
        for i,text in enumerate(lines):
            pen.text((18+(i//2)*(w+96),52+i%2*56),text,fill=14,font=font,anchor="ls")
    return canvas


def variants(pic,i):
    yield "upright",pic
    # Right-angle rotation in each direction, or upside down.
    yield "turned",pic.transpose([Image.Transpose.ROTATE_90,
                          Image.Transpose.ROTATE_270,Image.Transpose.ROTATE_180][i%3])
    yield "dark",ImageOps.invert(pic)
    tilted=pic.rotate((-1 if i%2 else 1)*(1.55+.32*(i%5)),expand=True,
                      fillcolor=245,resample=Image.Resampling.BICUBIC)
    yield "skew",tilted
    reduced=pic.resize((round(pic.width*.61),round(pic.height*.61)),Image.Resampling.LANCZOS)
    packet=io.BytesIO()
    reduced.save(packet,format="JPEG",quality=65)
    yield "resampled",Image.open(io.BytesIO(packet.getvalue())).copy()


def additions(rows,part):
    for lang in ("en","zh"):
        data=[r for r in rows if r["group"]=="font-"+lang]
        face=FONTROOT/FACES[part][int(lang=="zh")]
        with TTFont(str(face),fontNumber=0,lazy=True) as f:
            cmap=set(f.getBestCmap())
        for vertical in ([False,True] if lang=="zh" else [False]):
            layout="vertical" if vertical else "columns-"+lang
            for k in range(12):
                subset=data[4*k:4*k+4]
                lines=[r["label"] for r in subset]
                missing=sum(ord(ch) not in cmap for line in lines for ch in line)
                page=blocks(lines,face,vertical,k)
                for effect,view in variants(page,k):
                    yield dict(layout=layout,index=k,effect=effect,missing=missing,
                        source=[s["png"] for s in subset],text="\n".join(lines)),view


def pages(part,category):
    path=PAGES/(part+".json")
    if read(PUBLIC)[part]["index"]!=sha(path):
        raise ValueError("Corrupt page index")
    for entry in read(path)[category]:
        png=(PAGES/"images"/(entry["png"]+".png")).read_bytes()
        if hash_bytes(png)!=entry["png"]:
            raise ValueError("Corrupt page")
        yield entry,Image.open(io.BytesIO(png))


def build():
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    folder=PAGES/"images"
    folder.mkdir(parents=True,exist_ok=True)
    ledger=dict(code=sha(Path(__file__)),protocol=sha(EVIDENCE/"pages-plan.md"),
                panel=sha(EVIDENCE/"optical-panel.json"))
    unique=set()
    for part in ("dev","test"):
        assert sha(PANEL/(part+".json"))==read(EVIDENCE/"optical-panel.json")[part]["ledger"]
        rows=read(PANEL/(part+".json"))
        data=dict(original=[],typeset=[])
        for kind,construct in (("original",originals),("typeset",additions)):
            for record,im in construct(rows,part):
                payload=encode(im)
                key=hash_bytes(payload)
                if key in unique:
                    raise ValueError("Repeated picture")
                unique.add(key)
                (folder/(key+".png")).write_bytes(payload)
                data[kind].append({**record,"size":list(im.size),"png":key})
            print(part,kind,len(data[kind]),flush=True)
        dest=PAGES/(part+".json")
        write(dest,data)
        assert sorted(a["key"] for row in data["original"] for a in row["anchors"])==sorted(
            r["png"] for r in rows if "page" in r["loc"])
        ledger[part]=dict(index=sha(dest),pages=dict(Counter(x["book"] for x in data["original"])),
            targets=sum(len(x["anchors"]) for x in data["original"]),
            layouts=dict(Counter(x["layout"] for x in data["typeset"])),
            missing=sum(x["missing"]>0 for x in data["typeset"]),
            inputs=hash_bytes("".join(x["png"] for group in data.values() for x in group).encode()))
    write(PUBLIC,ledger)
    print("closed",len(unique),sha(PUBLIC))


if __name__=="__main__":
    build()
