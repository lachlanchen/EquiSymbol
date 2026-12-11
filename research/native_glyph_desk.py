"""Submit a fixed new picture in the visible native chat and retain its actual reply."""
import base64
import io
from pathlib import Path

from playwright.sync_api import sync_playwright

from research.native_transfer import serif
from research.native_glyph_data import OCR_PROMPT, RUN, PUBLIC, put, read, sha


def replay():
    dest=PUBLIC/"desk"
    dest.mkdir(parents=True,exist_ok=True)
    n=read(RUN/"transfer.json")["numbers"][0]
    path=dest/"number.png"
    serif(n,0).save(path)
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab=next(p for c in browser.contexts for p in c.pages if p.url.startswith("http://127.0.0.1:8182/"))
        tab.bring_to_front()
        tab.goto("http://127.0.0.1:8182/?model=native",wait_until="domcontentloaded")
        tab.locator("#picture").set_input_files(str(path.resolve()))
        tab.locator("#question").fill(OCR_PROMPT)
        with tab.expect_response(lambda r:r.url.endswith("/v1/chat") and r.request.method=="POST",timeout=120000) as pending:
            tab.locator("#send").click()
        response=pending.value
        if not response.ok:
            raise RuntimeError((response.status,response.text()[:300]))
        record=response.json()
        msg=response.request.post_data_json
        assert msg["reader"]=="native" and base64.b64decode(msg["messages"][0]["image"])==path.read_bytes()
        assert record["base"]=="EquiSymbol Native Glyph LM"
        tab.wait_for_function("!document.getElementById('send').disabled")
        assert tab.locator("article").last.locator("p").inner_text()==record["text"]
        ink=dest/"predicted-ink.png"
        ink.write_bytes(base64.b64decode(record.pop("predicted_ink_png"),validate=True))
        tab.screenshot(path=str(dest/"chat.png"))
        put(dest/"reply.json",dict(**record,expected=n,exact=record["text"]==n and record["stop"]=="eos",
            picture=sha(path),ink=sha(ink),screenshot=sha(dest/"chat.png")))


if __name__=="__main__":
    replay()
