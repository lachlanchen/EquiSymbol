"""Secondary test of a distinct typesetting of the same authentic Chinese passages."""
import io
from pathlib import Path
from statistics import mean
from PIL import Image, ImageDraw, ImageFont
from research.vision_data import WORK, atom, digest
from research.chat_assets import checksum
from research.vision_grounded_data import load
from research.vision_paired_data import FILES, PUBLIC, PRIVATE
from research.vision_paths import ilm_root
from research.vision_retention_data import comparison

FONT=Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")


def reserve():
    cases=load(PRIVATE/"test.json")
    saved=[]
    for name,files in FILES.items():
        passages={p["id"]:p["context"] for a in load(ilm_root()/"data/raw"/files[1])["data"] for p in a["paragraphs"]}
        font=ImageFont.truetype(str(FONT),28,index=2 if name=="cmrc" else 3,layout_engine=ImageFont.Layout.BASIC)
        for case in [r for r in cases if r["corpus"]==name][:16]:
            line=""
            lines=[]
            for char in passages[case["paragraph"]]:
                if line and (char=="\n" or font.getlength(line+char)>580):
                    lines.append(line)
                    line=""
                if char!="\n":
                    line+=char
            if line:
                lines.append(line)
            page=Image.new("RGB",(612,32+34*len(lines)),"white")
            draw=ImageDraw.Draw(page)
            for i,line in enumerate(lines):
                draw.text((16,8+34*i),line,font=font,fill="black")
            buffer=io.BytesIO()
            page.save(buffer,format="PNG")
            blob=buffer.getvalue()
            key=digest(blob)
            dest=WORK/"images"/key
            if not dest.exists():
                dest.write_bytes(blob)
            assert checksum(dest)==key and key!=case["image"]
            saved.append(dict(group=case["group"],corpus=name,original=case["image"],image=key,id=case["questions"][0]["id"]))
    atom(PUBLIC/"layout-sources.json",dict(protocol=checksum(Path("research/vision-paired-layout.md")),
         main=checksum(PUBLIC/"reservation.json"),font=checksum(FONT),cases=saved))


def evaluate(chat, name):
    from research.vision_grounded_evaluation import picture
    from research.score_paired_reading import literal
    cases={r["group"]:r for r in load(PRIVATE/"test.json")}
    sources=load(PUBLIC/"layout-sources.json")
    rows=[]
    for address in sources["cases"]:
        case=cases[address["group"]]
        q,other=case["questions"]
        conditions={"serif":picture(WORK/"images"/address["image"],address["image"])}
        if name=="released":
            conditions["no_page"]=None
        record=dict(group=case["group"],corpus=case["corpus"],id=q["id"])
        for mode,image in conditions.items():
            output=chat.answer(q["prompt"],image,64)
            f1,ex=comparison(output["text"],q["answers"],"zh")
            text=literal(output["text"])
            span=any(literal(a) in text for a in q["answers"]) and not any(literal(a) in text for a in other["answers"])
            record[mode]=dict(exact=ex,f1=f1,span=int(span),stop=output["stop"],text=output["text"],
                              ids=output["ids"],route=output["evidence"]["selected"])
        rows.append(record)
    atom(PRIVATE/(name+"-layout.json"),rows)
    modes=("serif","no_page") if name=="released" else ("serif",)
    atom(PUBLIC/(name+"-layout.json"),dict(reservation=checksum(PUBLIC/"layout-sources.json"),
        freeze=checksum(PRIVATE/(name+"-layout.json")),counts={mode:dict(n=len(rows),
        exact=sum(r[mode]["exact"] for r in rows),span=sum(r[mode]["span"] for r in rows),
        f1=mean(r[mode]["f1"] for r in rows)) for mode in modes}))


if __name__=="__main__":
    reserve()
