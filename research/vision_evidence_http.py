"""Replay the first newly correct paired decision through the ordinary local HTTP endpoint."""
import base64
from pathlib import Path
from time import monotonic
import requests
from research.chat_assets import checksum
from research.vision_data import WORK,atom,digest
from research.vision_grounded_data import load
from research.vision_page_evidence import PRIVATE,PUBLIC,CONFIG


def main(public=PUBLIC,private=PRIVATE,config=CONFIG):
    decision=load(public/"decision.json")
    if not decision["accepted"]:
        raise ValueError("No accepted evidence bundle")
    original,new=(decision["articles"][name]["rows"] for name in ("parent","fitted"))
    i=next(i for i,(a,b) in enumerate(zip(original,new)) if not a["joint"] and b["joint"])
    case=load(private/"test.json")[i]
    frozen=load(private/"fitted-answers.json")[i]
    out=[]
    for arm,key in (("page",case["image"]),("exchanged",case["donor"])):
        png=(WORK/"images"/key).read_bytes()
        if digest(png)!=key:
            raise ValueError("Page image changed")
        start=monotonic()
        payload=dict(messages=[dict(role="user",text=case["prompt"],image=base64.b64encode(png).decode())],
                     max_tokens=64,symbol_probabilities=True)
        r=requests.post("http://127.0.0.1:8182/v1/chat",json=payload,timeout=180)
        r.raise_for_status()
        value=r.json()
        previous=frozen["arms"][arm]
        if value["ids"]!=previous["ids"] or value["stop"]!=previous["stop"] or value["evidence"]["bundle"]!=checksum(config):
            raise ValueError("HTTP reply or active model differs from the frozen decision")
        if value["adapter_sha256"]!=previous["evidence"]["adapter"]:
            raise ValueError("Wrong learned residual")
        ink=base64.b64decode(value["predicted_ink_png"],validate=True)
        trace=value["symbol_probabilities"]
        if len(trace["rows"])==0:
            raise ValueError("Missing optical token trace")
        out.append(dict(arm=arm,image=key,reply=value["text"],stop=value["stop"],ids=value["ids"],route=value["evidence"],
                        trace=len(trace["rows"]),ink=digest(ink),device=value["device"],seconds=monotonic()-start))
    atom(public/"http.json",dict(selection="first newly correct paired answer",decision=checksum(public/"decision.json"),
        address=case["address"],prompt=case["prompt"],gold=case["answers"],serving=checksum(Path("radial/vision_evidence.py")),outputs=out))
    print([(r["arm"],r["reply"],r["route"]["selected"],r["device"]) for r in out])


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--utility",action="store_true")
    if p.parse_args().utility:
        from research import vision_page_utility as study
        main(study.PUBLIC,study.PRIVATE,study.CONFIG)
    else:
        main()
