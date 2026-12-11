"""A two-turn user-interface check on an invented, freshly rendered timetable."""
import argparse
import time
import base64
import io
import json
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from research.public_qa_data import FONT,sha,write

OUT=Path("evidence/dialogue-stage-v1/desk")
PROMPTS=[
    "请读这张接驳车时刻表。我在14:12到榕桥站，乘车要至少提前3分钟到站。去青石馆，最早能赶上哪一班？只写出发时间。",
    "如果我改为14:19到站，其他条件不变，最早能乘哪一班？请给出出发和到达时间。",
]
EXPECTED=[["14:18"],["14:27","14:44"]]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    im=Image.new("RGB",(800,328),"white");d=ImageDraw.Draw(im)
    font=ImageFont.truetype(str(FONT),28,index=2)
    d.text((22,12),"榕桥站 · 接驳车时刻表（模拟）",font=font,fill="black")
    table=[("目的地","出发","到达"),("青石馆","14:13","14:30"),("西园","14:16","14:24"),
           ("青石馆","14:18","14:35"),("西园","14:23","14:31"),("青石馆","14:27","14:44")]
    for i,row in enumerate(table):
        y=61+i*42
        for x,cell in zip((26,320,560),row):
            d.text((x,y),cell,fill="black",font=font)
        d.line((20,y+37,778,y+37),fill=(215,215,215))
    im.save(OUT/"timetable.png")
    write(OUT/"reservation.json",dict(image=sha(OUT/"timetable.png"),prompts=PROMPTS,expected_times=EXPECTED,
         rule="Extract distinct HH:MM times in reply order. Full credit requires precisely the expected times and a natural stop.",
         split="New demonstration only, two dependent turns on one authored table."))

def run():
    from playwright.sync_api import sync_playwright
    pre=json.loads((OUT/"reservation.json").read_bytes())
    assert sha(OUT/"timetable.png")==pre["image"] and pre["prompts"]==PROMPTS
    expected=json.loads((OUT.parent/"training.json").read_bytes())["checkpoint"]
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab=next(p for c in browser.contexts for p in c.pages if p.url.startswith("http://127.0.0.1:8182/"))
        tab.bring_to_front()
        tab.goto("http://127.0.0.1:8182/?model=dialogue",wait_until="domcontentloaded")
        assert tab.locator("#reader").input_value()=="human_dialogue_preview"
        tab.locator("#budget").select_option("256")
        tab.locator("#file").set_input_files(str(OUT/"timetable.png"))
        tab.locator("#thumb").wait_for(state="visible")
        tab.locator("#question").fill(PROMPTS[0])
        tab.screenshot(path=str(OUT/"before.png"))
        rows=[]
        for i,prompt in enumerate(PROMPTS):
            if i:tab.locator("#question").fill(prompt)
            started=time.monotonic()
            with tab.expect_response(lambda res:res.url.endswith("/v1/chat") and res.request.method=="POST",timeout=240000) as wait:
                tab.locator("#send").click()
            response=wait.value
            if response.status!=200:raise RuntimeError((response.status,response.text()[:200]))
            r=response.json();request=response.request.post_data_json
            assert len(request["messages"])==2*i+1 and request["messages"][-1]["text"]==prompt
            assert sha(OUT/"timetable.png")==__import__("hashlib").sha256(base64.b64decode(request["messages"][0]["image"])).hexdigest()
            if i:assert request["messages"][1]["text"]==rows[0]["answer"]
            assert r["adapter_sha256"]==expected
            tab.locator("article.assistant").nth(i).wait_for()
            assert r["text"].strip() in tab.locator("article.assistant").nth(i).inner_text()
            times=list(dict.fromkeys(re.findall(r'(?<![0-9])[0-9]{1,2}[:：][0-9]{2}(?![0-9])',r["text"])))
            times=[s.replace("：",":") for s in times]
            rows.append(dict(answer=r["text"],ids=r["ids"],stop=r["stop"],times=times,correct=times==EXPECTED[i] and r["stop"]=="eos",device=r["device"],elapsed_seconds=time.monotonic()-started))
            (OUT/f"ink-{i+1}.png").write_bytes(base64.b64decode(r["predicted_ink_png"],validate=True))
        tab.screenshot(path=str(OUT/"conversation.png"))
        write(OUT/"result.json",dict(reservation=sha(OUT/"reservation.json"),checkpoint=expected,
             rows=rows,screen=sha(OUT/"conversation.png")))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","run"])
    (prepare if p.parse_args().action=="prepare" else run)()
