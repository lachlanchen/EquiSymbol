"""Exercise the normal chat page API on a held-out visual sentence edit and a text query."""
import argparse
import base64
import io
from pathlib import Path
import time

import requests
from research.vision_data import atom,digest
from research.vision_printed_language import render


def replay(label):
    cases=[]
    for sentence in ["小周把三把蓝色雨伞放在西门。","小周把两把红色雨伞放在东门。",None]:
        item={"role":"user","text":"Translate the sentence in the image into English." if sentence else
              "Which freezes at a lower temperature, fresh water or seawater, and why? Answer in one sentence."}
        imgsha=None
        if sentence:
            buf=io.BytesIO()
            render(sentence).save(buf,format="PNG")
            img=buf.getvalue()
            imgsha=digest(img)
            item["image"]=base64.b64encode(img).decode("ascii")
        start=time.monotonic()
        res=requests.post("http://127.0.0.1:8182/v1/chat",json={"messages":[item],"max_tokens":75},timeout=240)
        res.raise_for_status()
        output=res.json()
        current=output.get("adapter_sha256")
        if (label=="original")!=(current is None):
            raise ValueError("Serving checkpoint disagrees with the requested replay label")
        if cases and current!=cases[0]["output"]["adapter_sha256"]:
            raise ValueError("Serving checkpoint changed during replay")
        raw=output.pop("predicted_ink_png",None)
        if raw:
            data=base64.b64decode(raw,validate=True)
            png=Path("evidence/multimodal/http")/(label+f"-{len(cases)}-ink.png")
            png.parent.mkdir(exist_ok=True,parents=True)
            png.write_bytes(data)
            output["predicted_ink_sha"]=digest(data)
        cases.append(dict(source=sentence,prompt=item["text"],source_png=imgsha,elapsed=time.monotonic()-start,output=output))
        print(cases[-1]["output"]["text"],flush=True)
    atom(Path("evidence/multimodal/http")/(label+".json"),cases)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("label",choices=["original","round-one","trained"])
    replay(ap.parse_args().label)
