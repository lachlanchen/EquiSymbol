"""Send the two original numeral inputs through the live public, device-local model."""
import argparse
from pathlib import Path
import re
import time
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

from research.native_glyph_data import OCR_PROMPT, PUBLIC, put, read, sha

SITE = "https://lachlan.lazying.art/EquiSymbol/chat/"


def check(directory):
    parity=read(directory/"parity.json")
    expected={case["case"]:case for case in parity["cases"]}
    assets={}
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context=browser.contexts[0]
        tab=next((p for p in context.pages if p.url.startswith(SITE)),None)
        if tab is None:
            tab=next(p for p in context.pages if p.url.startswith("http://127.0.0.1:8182/"))
        tab.bring_to_front()
        requests=[]
        context.on("request",lambda r:requests.append((r.method,r.url)))
        tab.goto(SITE+"?release="+str(parity["step"]),wait_until="domcontentloaded")
        tab.locator("#composer").wait_for(timeout=30000)
        for name in ("desk-first-development","desk"):
            tab.locator("#clear").click()
            tab.locator("#picture").set_input_files(str((PUBLIC/name/"number.png").resolve()))
            tab.locator("#question").fill(OCR_PROMPT)
            tab.locator("#limit").select_option("32")
            start=time.monotonic()
            tab.locator("#send").click()
            tab.locator("#thread .meta").wait_for(timeout=120000)
            section=tab.locator("#thread article").last
            actual=section.locator("p").first.inner_text()
            meta=section.locator(".meta")
            binding=meta.get_attribute("title")
            expected_stop="自然结束" if expected[name]["stop"]=="eos" else "达到长度上限"
            if binding!=parity["weights"] or actual!=expected[name]["text"] or expected_stop not in meta.inner_text():
                raise ValueError((name,binding,actual,meta.inner_text(),expected[name]["text"]))
            section.locator("summary").click()
            canvas=section.locator("canvas")
            visible=canvas.evaluate("""c=>Array.from(c.getContext('2d').getImageData(0,0,c.width,c.height).data).filter((_,i)=>i%4===0)""")
            if len(visible)!=expected[name]["ink_cells"]:
                raise ValueError("Displayed ink dimensions differ")
            tab.screenshot(path=str(directory/(name+".png")),full_page=True)
            assets[name]=dict(input_sha256=sha(PUBLIC/name/"number.png"),text=actual,
                  metadata=meta.inner_text(),ink_sha256=__import__("hashlib").sha256(bytes(visible)).hexdigest(),
                  screenshot=sha(directory/(name+".png")),seconds=time.monotonic()-start)
        if any(method=="POST" for method,url in requests if urlparse(url).hostname in {"lachlan.lazying.art","raw.githubusercontent.com"}):
            raise ValueError("Observed an unexpected inference request")
        if not any("model.safetensors" in address for _,address in requests):
            raise ValueError("Browser did not request the native weights")
        put(directory/"public-desk.json",dict(url=SITE,weights=parity["weights"],step=parity["step"],
            parity=sha(directory/"parity.json"),cases=assets,asset_urls=sorted({u for _,u in requests if "raw.githubusercontent.com" in u})))
        print(assets,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    check(p.parse_args().directory)
