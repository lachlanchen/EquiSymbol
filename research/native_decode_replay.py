"""Compare the released CPU decoder to cached generation on fixed real requests."""
import base64
import time

import numpy as np
import torch
from PIL import Image

from radial.native_chat import restore
from radial.native_decode import generate_cached
from research.native_glyph_data import ASSETS, RUN, PUBLIC, OCR_PROMPT, put, read
from research.native_transfer import serif


def run():
    torch.set_num_threads(1)
    model,tok,release=restore(ASSETS)
    panel=read(RUN/"transfer.json")
    examples=[]
    for i,n in enumerate(panel["numbers"][:4]):
        examples.append((OCR_PROMPT,serif(n,i)))
    for row in panel["characters"][:2]:
        with Image.open(row["duan_full"]) as im:
            examples.append((row["prompt"],im.convert("L")))
    examples.extend([(r["en"],None) for r in panel["translations"][:2]])
    records=[]
    for i,(q,image) in enumerate(examples):
        turns=[("user",q)]
        values={}
        for label in (("full","cached") if i%2==0 else ("cached","full")):
            begin=time.monotonic()
            if label=="full":
                answer,ink=model.reply(tok,turns,image,32)
            else:
                answer,ink=generate_cached(model,tok,turns,image,32)
            values[label]=(answer,ink,time.monotonic()-begin)
        (a,ink,t),(b,other,u)=values["full"],values["cached"]
        if any(a[k]!=b[k] for k in ("ids","text","stop")):
            raise ValueError("Cached decoder changed a release answer")
        diff=np.abs(np.asarray(ink).astype(int)-np.asarray(other).astype(int))
        records.append(dict(index=i,output=a["text"],tokens=len(a["ids"]),stop=a["stop"],full_s=t,cached_s=u,
                            max_ink_pixel_error=int(diff.max()),different_ink_pixels=int((diff!=0).sum())))
    put(PUBLIC/"decode-parity.json",dict(weights=release["weights"],step=release["step"],records=records,
        full_seconds=sum(r["full_s"] for r in records),cached_seconds=sum(r["cached_s"] for r in records)))


if __name__=="__main__":
    run()
