"""Compare the existing production decoder with and without the displayed evidence."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from PIL import Image
from research.chat_assets import checksum
from research.historical_glyph_data import WORK,PUBLIC
from research.vision_data import atom
from research.vision_paths import gpu_lock

QUESTION="请解释「{}」的早期字形怎样构成，资料收录了哪些类别。无法确定之处请说明。"
DESK="http://127.0.0.1:8182/glyphs/"


def accessible(c,d,question):
    from radial.historical_glyph import LABELS
    entry=d["shuowen"][0]
    return ("随图可读资料 · "+c+"\nEVOBC 收录类别："+ "、".join(LABELS[int(i)] for i in sorted(d["forms"],key=int))
        +"\n《说文解字》卷"+entry[1]+"："+entry[2]+"\nUnihan："+d.get("definition","")+"\nWiktionary："+d.get("origin","")
        +"\n请区分文献解释与推测；类别不代表各时期直接传承。\n\n"+question)


def sources(dual=False):
    from playwright.sync_api import sync_playwright
    pool=[]
    for p in Path("docs/glyphs/sources").glob("*.json"):
        for c,d in json.loads(p.read_bytes()).items():
            if d["fit"] is False and d.get("origin","").startswith(("Pictogram","Ideogram","Compound","Phono-semantic")) and d.get("shuowen") and len(d["forms"])>=2:
                pool.append((c,d))
    pool.sort(key=lambda pair:hashlib.sha256(("equihistory-text/"+pair[0]).encode()).hexdigest())
    with sync_playwright() as pw:
        chrome=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context=chrome.contexts[0]
        tab=next((t for t in context.pages if t.url.startswith(DESK)),None) or context.new_page()
        tab.goto(DESK); tab.bring_to_front(); tab.locator("#study").wait_for()
        cases=[]
        for char,d in pool[12 if dual else 0:24 if dual else 12]:
            tab.locator("#head").fill(char);tab.locator("#run").click()
            tab.wait_for_function("c=>document.querySelector('#title').textContent===c",arg=char)
            path=WORK/(char+".png")
            with tab.expect_download() as info:tab.locator("#download").click()
            info.value.save_as(path)
            cases.append(dict(accessible_sha=hashlib.sha256(accessible(char,d,QUESTION.format(char)).encode()).hexdigest(),head=char,image=checksum(path),question=QUESTION.format(char),categories=list(d["forms"])))
        atom(PUBLIC/("dual-sources.json" if dual else "reading-sources.json"),dict(cases=cases,eligible=len(pool)))


def predict(dual=False):
    import torch
    from radial.vision_chat import PROMOTED
    from radial.vision_evidence_serving import configuration,restore
    with gpu_lock().open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(2)
        assert torch.cuda.device_count()==1
        weight=checksum(PROMOTED)
        net=restore("cuda",PROMOTED,configuration(weight))
        out=[];cards={}
        for row in json.loads((PUBLIC/("dual-sources.json" if dual else "reading-sources.json")).read_bytes())["cases"]:
            c=row["head"];p=WORK/(c+".png"); assert checksum(p)==row["image"]
            with Image.open(p) as im:
                d=json.loads((Path("docs/glyphs/sources")/(str(ord(c)%128)+".json")).read_bytes())[c]
                both=accessible(c,d,row["question"])
                if dual and hashlib.sha256(both.encode()).hexdigest()!=row["accessible_sha"]:
                    raise ValueError("Visible text changed")
                for source,img in (("pictured",im.convert("RGB")),("dual",im.convert("RGB")) if dual else ("closed",None)):
                    reply=net.answer(both if source=="dual" else row["question"],img,224)
                    key=hashlib.sha256((c+"\0"+reply["text"]).encode()).hexdigest()
                    cards[key]=dict(head=c,text=reply["text"])
                    out.append(dict(card=key,arm=source,head=c,ids=reply["ids"],stop=reply["stop"],text=reply["text"]))
        atom(PUBLIC/("dual-outputs.json" if dual else "reading-outputs.json"),dict(rows=out,weights=weight,config=net.bundle))
        atom(WORK/("dual-cards.json" if dual else "reading-cards.json"),{k:cards[k] for k in sorted(cards)})


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("sources","predict"))
    parser.add_argument("--dual",action="store_true")
    args=parser.parse_args()
    {"sources":sources,"predict":predict}[args.action](args.dual)
