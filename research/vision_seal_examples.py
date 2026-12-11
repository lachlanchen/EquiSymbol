"""Prepare two attributed original book crops and draw the matched held replies."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image,ImageDraw,ImageFont

PAPER=Path("paper/visual-language")
SOURCE=PAPER/"seal-examples"
RECORD=Path("evidence/multimodal/transfer/serving.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def collect():
    from research.vision_book_round import EVIDENCE,ZIP
    release=json.loads(RECORD.read_text())
    rows=release["seals"]
    chosen=[next((i,r) for i,r in enumerate(rows) if r["head_hit"]==flag) for flag in (False,True)]
    bank={r["source"]:r for r in map(json.loads,gzip.open(EVIDENCE/"fit.jsonl.gz","rt"))}
    SOURCE.mkdir(exist_ok=True)
    out=[]
    with ZipFile(ZIP) as z:
        for i,row in chosen:
            original=bank[row["source"]]
            target=original["head"]+"。"+original["text"]
            jpeg=z.read(row["member"])
            if sha(jpeg)!=row["source"] or sha(target.encode())!=row["reference_sha"]:
                raise ValueError("Original source or response is not authenticated")
            name=f"held-{i+1}.jpg"
            (SOURCE/name).write_bytes(jpeg)
            out.append(dict(rank=i+1,image=name,source=sha(jpeg),member=row["member"],reference=target,
                            output=row["response"]["text"],stop=row["response"]["stop"]))
    (SOURCE/"cases.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")


def draw():
    rows=json.loads((SOURCE/"cases.json").read_text())
    confirmed=json.loads(RECORD.read_text())["seals"]
    image=Image.new("RGB",(1220,452),"white")
    pen=ImageDraw.Draw(image)
    latin=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",25)
    bold=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",24)
    han=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",41,index=3)
    for i,row in enumerate(rows):
        src=SOURCE/row["image"]
        item=confirmed[row["rank"]-1]
        if sha(src.read_bytes())!=item["source"] or item["response"]["text"]!=row["output"] or sha(row["reference"].encode())!=item["reference_sha"]:
            raise ValueError("Figure no longer matches original test data")
        y=12+221*i
        with Image.open(src) as im:
            shown=im.convert("RGB")
            shown.thumbnail((180,185),Image.Resampling.LANCZOS)
            image.paste(shown,((204-shown.width)//2,y+(188-shown.height)//2))
        label="First incorrect headword" if i==0 else "First correct headword"
        pen.text((218,y),f"{label} (source {row['rank']}/32)",font=bold,fill="#192930")
        for k,(label,text) in enumerate((("Edition",row["reference"]),("Model",row["output"]))):
            line=y+52+66*k
            pen.text((218,line+12),label,font=latin,fill="#354047")
            pen.text((346,line-2),text,font=han,fill="#152129")
    pen.line((12,219,1206,219),fill="#b6c0c0",width=2)
    image.save(PAPER/"held-seals.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--collect",action="store_true")
    if p.parse_args().collect:
        collect()
    draw()
