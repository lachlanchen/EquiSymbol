"""Compile a physical token alphabet from the pinned tokenizer and Noto Sans CJK SC."""

from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoTokenizer
from research.chat_assets import checksum
from research.vision_data import atom

BASE=Path(".local/multimodal/base")
ATLAS=Path("models/vision-chat/alphabet.npz")
FONT=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def build():
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    n=json.loads((BASE/"config.json").read_text())["text_config"]["vocab_size"]
    face=ImageFont.truetype(str(FONT),size=23,index=2,layout_engine=ImageFont.Layout.BASIC)
    with TTFont(FONT,fontNumber=2) as font:
        cmap=font.getBestCmap()
    @lru_cache(maxsize=16384)
    def glyph(c):
        advance=max(1,round(face.getlength(c)))
        canvas=Image.new("L",(max(advance,28),34))
        ImageDraw.Draw(canvas).text((1,26),c,fill=255,font=face,anchor="ls")
        return canvas,advance
    tiles=np.zeros((n,16,32),dtype="uint8")
    special=set(tok.all_special_ids)
    readable=0
    for i in range(len(tok)):
        if i in special:
            continue
        text=tok.decode([i],clean_up_tokenization_spaces=False).strip()
        if not text or "\ufffd" in text or len(text)>32 or any(ord(c) not in cmap or not c.isprintable() for c in text):
            continue
        parts=[glyph(c) for c in text]
        canvas=Image.new("L",(sum(a for _,a in parts)+8,34))
        x=0
        for im,advance in parts:
            # Lighten preserves ink over an adjacent glyph's side bearing.
            from PIL import ImageChops
            width=min(im.width,canvas.width-x)
            dest=canvas.crop((x,0,x+width,34))
            canvas.paste(ImageChops.lighter(dest,im.crop((0,0,width,34))),(x,0))
            x+=advance
        box=canvas.getbbox()
        if not box:
            continue
        tile=canvas.crop(box)
        tile.thumbnail((30,14),Image.Resampling.LANCZOS)
        image=Image.new("L",(32,16))
        image.paste(tile,((32-tile.width)//2,(16-tile.height)//2))
        tiles[i]=np.asarray(image);readable+=1
    ATLAS.parent.mkdir(parents=True,exist_ok=True)
    temp=ATLAS.with_suffix(".tmp.npz")
    np.savez_compressed(temp,tiles=tiles)
    temp.replace(ATLAS)
    receipt=dict(vocab_rows=n,optically_covered=readable,atlas=checksum(ATLAS),
                 font=checksum(FONT),font_face="Noto Sans CJK SC / index 2",
                 tokenizer=checksum(BASE/"tokenizer.json"),cell=[16,32],dtype="uint8")
    atom(ATLAS.parent/"alphabet.json",receipt)
    print(json.dumps(receipt),flush=True)

if __name__=="__main__":
    build()
