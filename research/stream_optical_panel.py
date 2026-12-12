"""Bind original page regions and unseen-typeface reprints before fitting the reader.

Only offsets, file digests and counts leave the private data directory.
"""
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import unicodedata

import fitz
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from research.stream_legend import (ROOT,EVIDENCE,FONTROOT,SHELF,sha,read,write)
from research.stream_line_data import database, NATIVE, SCANS, split,RAW

PANEL = ROOT/"optical-panel"
PDF = {"ayto":"Word Origins.pdf","jin-root":"金正基-英语词根词典.pdf","jin-affix":"金正基-英语词缀词典.pdf",
       "dou":"汉字字源_ 当代新说文解字.pdf","illustrated":"图解汉字起源.pdf",
       "thousand":"细说汉字：1000个汉字的起源与演变.pdf",
       "evolution-2":"892183580-汉字演变五百例-第2版.pdf",
       "evolution-supplement":"汉字演变五百例及续编.pdf"}
FACES = dict(dev=["truetype/liberation/LiberationSansNarrow-Regular.ttf","truetype/arphic-gbsn00lp/gbsn00lp.ttf"],
             test=["truetype/dejavu/DejaVuSerif.ttf","truetype/arphic/uming.ttc"])


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def order(x):
    return hash_bytes(("optical-region-v1/"+str(x)).encode())


def encode(image):
    buf = BytesIO()
    image.save(buf,format="PNG")
    return buf.getvalue()


def ayto(doc,part):
    pool = []
    for page in range(15,565):
        if split(page)!=part:
            continue
        for ib,b in enumerate(doc[page-1].get_text("dict",flags=0)["blocks"]):
            for il,l in enumerate(b.get("lines",[])):
                if not l["spans"] or any(s["size"]<7.8 or max(s["color"].to_bytes(3,"big"))>64 for s in l["spans"]):
                    continue
                label = "".join(s["text"] for s in l["spans"]).strip()
                x,y,a,z = l["bbox"]
                if not (30 < y < 626 and a-x<200 and 11<len(label)<58 and
                        re.fullmatch("[A-Za-z ,;:.'?!()\\-]+",label)):
                    continue
                pool.append((page,[x,y,a,z],label,[ib,il]))
    return pool


def jin(book,extra):
    slug=book.split("-")[1]
    path=Path.home()/("Nutstore Files/Share/LLMRAG/vocabulary-dictionaries-editorial-polish/"
         f"english-{slug}-dictionary-jin/new-color-editorial-version/output/json/entries-editorial.jsonl")
    extra[book+"-editorial"]=sha(path)
    pool=[]
    with path.open() as f:
        for i,line in enumerate(f):
            x=json.loads(line)
            if re.fullmatch("[a-z]{2,16}",x.get("headword") or "") and x.get("cell_bboxes") and x["cell_bboxes"][0]:
                pool.append((x["source_page"],x["cell_bboxes"][0],x["headword"],i))
    return pool


def scan(book):
    with database(book) as db:
        q = db.execute("select page,box,text,confidence from ocr_reading order by page,box,text")
        return [(n,json.loads(box),s,float(a)) for n,box,s,a in q if n>=12 and
                (book,n)!=("evolution-supplement",590) and len(re.sub(r"\s","",s))>=4]


def extract(doc,book,page,box):
    pg=doc[page-1]
    if book=="ayto":
        pix=pg.get_pixmap(matrix=fitz.Matrix(3,3),clip=fitz.Rect(box),colorspace=fitz.csGRAY)
        return Image.frombytes("L",(pix.width,pix.height),pix.samples)
    s = (1600 if book in NATIVE else 1100)/pg.rect.width
    p=pg.get_pixmap(matrix=fitz.Matrix(s,s),colorspace=fitz.csGRAY)
    pix=Image.frombytes("L",(p.width,p.height),p.samples)
    if book in NATIVE:
        a,b,c,d=(np.asarray(box)*[p.width,p.height,p.width,p.height]).astype(int)
        return pix.crop((max(0,a-2),max(0,b-1),min(c+2,p.width),min(d+2,p.height)))
    return pix.crop(box)


def make_printed(lines,face,seed,distort):
    rng=np.random.default_rng(seed)
    size=int(rng.integers(22,39))
    font=ImageFont.truetype(str(FONTROOT/face),size)
    gap=int(size*1.42)
    pad=int(rng.integers(6,45))
    width=round(max(font.getlength(t) for t in lines))+pad+int(rng.integers(10,84))
    image=Image.new("L",(width,gap*len(lines)+16),int(rng.integers(226,256)))
    draw=ImageDraw.Draw(image)
    for i,line in enumerate(lines):
        draw.text((pad,6+i*gap+size),line,font=font,anchor="ls",fill=int(rng.integers(0,54)))
    if distort:
        angle=float(rng.uniform(-2,2))
        image=image.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=246)
        image=image.resize((int(image.width*.78),int(image.height*.78)),Image.Resampling.LANCZOS)
        data=np.asarray(image,dtype=np.float32)+rng.normal(0,4,(image.height,image.width))
        image=Image.fromarray(np.clip(data,0,255).astype(np.uint8))
    return image


def build():
    (PANEL/"png").mkdir(exist_ok=True,parents=True)
    public={"files":{},"source":sha(Path(__file__))}
    assigned, seen = set(), set()
    for part in ("dev","test"):
        cases=[]
        def keep(group,img,label,locator,source):
            data=encode(img)
            digest=hash_bytes(data)
            if digest in assigned:
                raise ValueError("Duplicate pixel input")
            assigned.add(digest)
            (PANEL/"png"/(digest+".png")).write_bytes(data)
            cases.append(dict(group=group,png=digest,width=img.width,height=img.height,
                         label=label,loc=locator,source=source))
        for book in NATIVE+SCANS:
            src=Path.home()/"Downloads"/PDF[book]
            public["files"][book]=sha(src)
            with fitz.open(src) as doc:
                if book=="ayto":
                    pool,goal=ayto(doc,part),144
                elif book in NATIVE:
                    pool,goal=jin(book,public["files"]),80
                else:
                    pool,goal=scan(book),32
                count=0
                for n,box,label,loc in sorted(pool,key=lambda row:order((book,row[:2]))):
                    if split(n)!=part:
                        continue
                    label=unicodedata.normalize("NFC",label)
                    norm=re.sub(r"\s+","",label).casefold()
                    if norm in seen:
                        continue
                    img=extract(doc,book,n,box)
                    keep(book,img,label,dict(page=n,box=box,index=loc),
                         "digital" if book=="ayto" else "edited heading" if book in NATIVE else "legacy machine")
                    seen.add(norm)
                    count+=1
                    if count==goal:
                        break
        en=[r["label"] for r in cases if r["group"]=="ayto"]
        name="dev" if part=="dev" else "trial"
        textfile=RAW/"cmrc2018"/f"cmrc2018_{name}.json"
        public["files"][textfile.name]=sha(textfile)
        zh=[]
        for item in read(textfile)["data"]:
            for par in item["paragraphs"]:
                for s in re.findall("[一-鿿]{8,18}",par["context"]):
                    if s not in seen:
                        zh.append(s)
                        seen.add(s)
                        break
        zh=sorted(zh,key=order)[:144]
        assert min(len(en),len(zh))==144,(len(en),len(zh))
        for m,lang in enumerate(("en","zh")):
            face=FACES[part][m]
            public["files"][face]=sha(FONTROOT/face)
            words=(en,zh)[m]
            for i,s in enumerate(words[:72]):
                keep("font-"+lang,make_printed([s],face,11+i,i%2),s,
                     dict(face=face,distorted=i%2),"reprint")
            for i in range(24):
                lines=words[72+3*i:75+3*i]
                keep("page-"+lang,make_printed(lines,face,1519+i,i%2),"\n".join(lines),
                     dict(face=face,distorted=i%2),"reprint")
        rng=np.random.default_rng(99173 if part=="dev" else 96835)
        for i in range(64):
            numbers="".join(map(str,rng.integers(0,10,int(rng.integers(4,12)))))
            keep("digits",make_printed([numbers],FACES[part][0],411+i,i%2),numbers,
                 dict(distorted=i%2),"random string")
        for i in range(48):
            s=zh[i]+": "+en[i][:30].strip()
            keep("mixed",make_printed([s],FACES[part][1],619+i,i%2),s,
                 dict(distorted=i%2),"mixed reprint")
        address=PANEL/(part+".json")
        write(address,cases)
        public[part]=dict(n=len(cases),counts=dict(Counter(x["group"] for x in cases)),
                          ledger=sha(address),pixel_digest=hash_bytes("".join(x["png"] for x in cases).encode()))
        print(part,public[part],flush=True)
    write(EVIDENCE/"optical-panel.json",public)


if __name__=="__main__":
    build()
