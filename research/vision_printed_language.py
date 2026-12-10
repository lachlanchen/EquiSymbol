"""Read actual pictured bilingual sentences using the same free chat route as uploads."""
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from research.vision_alphabet import FONT
from research.vision_data import atom,digest


def render(sentence):
    font=ImageFont.truetype(str(FONT),size=26,index=2,layout_engine=ImageFont.Layout.BASIC)
    lines=[]
    line=""
    for c in sentence:
        if line and (c=="\n" or font.getlength(line+c)>720):
            lines.append(line)
            line=""
        if c!="\n":
            line+=c
    if line:
        lines.append(line)
    image=Image.new("RGB",(760,28+40*len(lines)),"white")
    d=ImageDraw.Draw(image)
    for i,line in enumerate(lines):
        d.text((16,10+40*i),line,font=font,fill="black")
    return image


def evaluate_pictures(chat,held,path,metric):
    cohort=[r for r in held if r["task"]=="translation"]
    rows=[]
    sample=path.parent/"specimens"
    sample.mkdir(exist_ok=True)
    for i,r in enumerate(cohort):
        instruction,sentence=r["prompt"].split("\n",1)
        pic=render(sentence)
        buf=io.BytesIO()
        pic.save(buf,format="PNG")
        before_selection=(i==0 or i==1)
        messages=[{"role":"user","content":[{"type":"image"},{"type":"text","text":instruction}]}]
        output=chat.generate(messages,[pic],100,pixels=before_selection)
        returned=output.pop("predicted_ink_png",None)
        record=dict(group=r["group"],image_sha=digest(buf.getvalue()),score=metric("translation",output["text"],r["answer"]),output=output)
        if before_selection and returned:
            import base64
            ink=base64.b64decode(returned,validate=True)
            name=path.stem+f"-{i}-ink.png"
            (sample/name).write_bytes(ink)
            record.update(predicted_ink=name,predicted_ink_sha=digest(ink))
        rows.append(record)
    atom(path,dict(n=len(rows),mean_chrf=sum(r["score"] for r in rows)/len(rows),rows=rows))
