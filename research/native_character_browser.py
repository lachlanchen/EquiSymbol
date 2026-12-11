"""Verify the first reserved character through the workstation's public native UI."""
import argparse
import base64
import hashlib
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import sync_playwright

from research.native_copy_data import read,write

QUESTION="图里的《说文》怎样解释这个字？请指出表示字义和读音的构件。"


def capture(destination):
    record=destination/"reply.json"
    if record.exists():
        raise FileExistsError(record)
    case=read(Path(".local/native-glyph-v1/transfer.json"))["characters"][0]
    url="http://127.0.0.1:8182/glyphs/?char="+quote(case["head"])
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab=next(p for ctx in browser.contexts for p in ctx.pages if p.url.startswith("http://127.0.0.1:8182/"))
        tab.bring_to_front()
        tab.goto(url,wait_until="domcontentloaded")
        tab.locator("#ask").wait_for(state="visible",timeout=30000)
        if tab.locator("#mode").input_value()!="native" or tab.locator("#withparts").is_checked():
            raise ValueError("The page did not open on the unaided native model")
        tab.locator("#question").fill(QUESTION)
        with tab.expect_response(lambda r:r.url.endswith("/v1/chat") and r.request.method=="POST",timeout=120000) as event:
            tab.locator("#ask button").click()
        response=event.value
        if not response.ok:
            raise RuntimeError((response.status,response.text()[:180]))
        payload=response.request.post_data_json
        turns=payload["messages"]
        if payload["reader"]!="native" or len(turns)!=1 or turns[0]["text"]!=QUESTION:
            raise ValueError("The browser changed or augmented the user's question")
        picture=base64.b64decode(turns[0]["image"],validate=True)
        result=response.json()
        tab.wait_for_function("!document.querySelector('#ask button').disabled")
        displayed=tab.locator("#turns p").last.inner_text()
        if displayed!=result["text"] or result["base"]!="EquiSymbol Native Glyph LM":
            raise ValueError("Displayed reply differs from the model")
        destination.mkdir(parents=True,exist_ok=True)
        tab.locator("#turns").scroll_into_view_if_needed()
        tab.screenshot(path=str(destination/"chat.png"))
        ink=base64.b64decode(result.pop("predicted_ink_png"),validate=True)
        (destination/"predicted-ink.png").write_bytes(ink)
        write(record,dict(head=case["head"],selection="First original reserved Duan head",question=QUESTION,
            source_sha256=hashlib.sha256(picture).hexdigest(),source_bytes=len(picture),model=result,
            reference=dict(gloss=case["opening"],semantic=case["semantic"],phonetic=case["phonetic"])))
        print(case["head"],result["step"],result["stop"],repr(result["text"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    capture(p.parse_args().destination)
