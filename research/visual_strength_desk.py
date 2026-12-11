import base64
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from research.public_qa_data import sha,write
from research.visual_strength_data import OUT,sources
from research.table_reasoning_data import ROOT
from research.vision_bridge_data import read

def run():
    dest=OUT/"desk"
    dest.mkdir(exist_ok=True)
    result=read(OUT/"result.json")
    assert result["qualified"] is True
    case=sources("held")["bus"][0]
    file=ROOT/"pages"/(case["page"]+".png")
    (dest/"input.png").write_bytes(file.read_bytes())
    assert sha(dest/"input.png")==case["page"]
    freeze=read(OUT/"held-freeze.json")
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab=next(p for c in browser.contexts for p in c.pages if p.url in ("http://127.0.0.1:8182/?model=visual","http://127.0.0.1:8182/?model=adaptive"))
        tab.goto("http://127.0.0.1:8182/?model=adaptive")
        tab.bring_to_front()
        assert tab.locator("#reader").input_value()=="adaptive_bridge"
        tab.locator("#budget").select_option("512")
        tab.locator("#file").set_input_files(str(file.resolve()))
        tab.locator("#thumb").wait_for(state="visible")
        rows=[]
        for i,q in enumerate(case["questions"]):
            tab.locator("#question").fill(q)
            with tab.expect_response(lambda r:r.url.endswith("/v1/chat") and r.request.method=="POST",timeout=240000) as pending:
                tab.locator("#send").click()
            resp=pending.value
            if not resp.ok:raise RuntimeError((resp.status,resp.text()[:500]))
            r=resp.json();req=resp.request.post_data_json
            tab.wait_for_function("!document.getElementById('send').disabled")
            assert req["reader"]=="adaptive_bridge" and req["messages"][-1]["text"]==q
            assert base64.b64decode(req["messages"][0]["image"])==file.read_bytes()
            if i:assert req["messages"][1]["text"]==rows[0]["text"]
            assert r["adapter_sha256"]==freeze["bridge"] and r["strength_model_sha256"]==freeze["gate"]
            assert r["visual_strength"]==freeze["strengths"][case["page"]]
            assert r["text"].strip() in tab.locator("article.assistant").last.inner_text()
            ink=dest/(str(i+1)+"-ink.png");ink.write_bytes(base64.b64decode(r.pop("predicted_ink_png"),validate=True))
            rows.append(dict(**r,ink=sha(ink)))
        tab.screenshot(path=str(dest/"conversation.png"),full_page=True)
    write(dest/"result.json",dict(selection="first held timetable",id=case["id"],questions=case["questions"],
          answers=case["answers"],source=case["page"],actual=rows,screenshot=sha(dest/"conversation.png")))

def numeric_replay():
    """Show the first held arithmetic problem after the timetable conversation."""
    expected = read(OUT/"demo/reply.json")
    dest = OUT/"desk"
    with sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab = next(p for c in browser.contexts for p in c.pages if p.url.endswith("8182/?model=adaptive"))
        tab.bring_to_front()
        tab.locator("#clear").click()
        tab.locator("#budget").select_option("512")
        tab.locator("#file").set_input_files(str((OUT/"demo/input.png").resolve()))
        tab.locator("#thumb").wait_for(state="visible")
        tab.locator("#question").fill(expected["question"])
        with tab.expect_response(lambda r:r.url.endswith("/v1/chat") and r.request.method=="POST",timeout=240000) as pending:
            tab.locator("#send").click()
        response = pending.value
        if not response.ok:
            raise RuntimeError((response.status,response.text()[:500]))
        actual = response.json()
        tab.wait_for_function("!document.getElementById('send').disabled")
        for key in ("text","ids","stop","visual_strength"):
            assert actual[key] == expected[key]
        assert actual["adapter_sha256"]==expected["checkpoint"] and actual["strength_model_sha256"]==expected["gate"]
        assert base64.b64decode(actual.pop("predicted_ink_png"),validate=True) == (OUT/"demo/bridge-adaptive.png").read_bytes()
        assert actual["text"].strip() in tab.locator("article.assistant").last.inner_text()
        tab.screenshot(path=str(dest/"arithmetic.png"),full_page=True)
        write(dest/"arithmetic.json",dict(id=expected["id"],source=expected["source"],question=expected["question"],
              answer=expected["reference"],response=actual,cli=sha(OUT/"demo/reply.json"),screenshot=sha(dest/"arithmetic.png")))


if __name__=="__main__":
    run()
    numeric_replay()
