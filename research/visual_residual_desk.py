"""Check free translation and a disclosed first-success timetable on the visible chat."""
import base64
import json
import time
from pathlib import Path
from playwright.sync_api import sync_playwright
from research.public_qa_data import sha,write
from research.table_reasoning_data import ROOT,OUT as TABLE
from research.table_reasoning import cohort

OUT=Path("evidence/visual-residual-v1/desk")
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    score=json.loads((TABLE/"scores.json").read_bytes())
    test=cohort("test-bus")
    i=next(i for i,good in enumerate(score["per_case"]["table"]["matched_both"]) if good)
    case=test[i];source=ROOT/"pages"/(case["page"]+".png")
    expected=json.loads((TABLE/"fit.json").read_bytes())["checkpoint"]
    (OUT/"source.png").write_bytes(source.read_bytes())
    assert sha(OUT/"source.png")==case["page"]
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab=next(p for c in browser.contexts for p in c.pages if p.url.startswith("http://127.0.0.1:8182/"))
        tab.bring_to_front();tab.goto("http://127.0.0.1:8182/?model=visual",wait_until="domcontentloaded")
        assert tab.locator("#reader").input_value()=="visual_residual_preview"
        def send(prompt, name):
            tab.locator("#question").fill(prompt);start=time.monotonic()
            with tab.expect_response(lambda r:r.url.endswith("/v1/chat") and r.request.method=="POST",timeout=240000) as wait:
                tab.locator("#send").click()
            response=wait.value
            if response.status!=200:raise RuntimeError((response.status,response.text()[:150]))
            r=response.json();req=response.request.post_data_json
            assert r["adapter_sha256"]==expected and req["reader"]=="visual_residual_preview" and req["messages"][-1]["text"]==prompt
            tab.locator("#send").wait_for();tab.wait_for_function("!document.getElementById('send').disabled")
            assert r["text"].strip() in tab.locator("article.assistant").last.inner_text()
            (OUT/(name+"-ink.png")).write_bytes(base64.b64decode(r["predicted_ink_png"],validate=True))
            return dict(conditioning=r["conditioning"],prompt=prompt,reply=r["text"],stop=r["stop"],ids=r["ids"],device=r["device"],wall_seconds=time.monotonic()-start),req
        tr,_=send("请译成自然的英文：请把蓝色文件夹留在二楼前台，我明早九点来取。","translation")
        tab.screenshot(path=str(OUT/"translation.png"))
        tab.locator("#clear").click()
        tab.locator("#file").set_input_files(str(source));tab.locator("#thumb").wait_for(state="visible")
        a,req=send(case["questions"][0],"first")
        tab.get_by_role("button",name="View original attachment").click()
        assert tab.locator("#source-dialog").is_visible()
        assert base64.b64decode(tab.locator("#source-original").get_attribute("src").split(",")[1])==source.read_bytes()
        tab.get_by_role("button",name="Close",exact=True).click()
        b,req=send(case["questions"][1],"followup")
        assert req["messages"][1]["text"]==a["reply"] and base64.b64decode(req["messages"][0]["image"])==source.read_bytes()
        tab.screenshot(path=str(OUT/"conversation.png"))
        write(OUT/"result.json",dict(checkpoint=expected,selection="First both-correct route in the frozen 64-token batch; live singleton at 256 tokens.",
            route=case["route"],id=case["id"],source=case["page"],expected=case["answers"],source_zoom_verified=True,turns=[a,b],translation=tr,
            screenshot=sha(OUT/"conversation.png")))
if __name__=="__main__":run()
