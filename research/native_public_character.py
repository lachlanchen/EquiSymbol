"""Verify actual public glyph-page handoff and local-browser generation against Python."""
import argparse
import base64
import hashlib
import io
from pathlib import Path
from urllib.parse import quote

from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from radial.native_chat import restore
from radial.native_decode import generate_cached
from research.native_character_browser import QUESTION
from research.native_glyph_data import RUN,read,sha,put


def check(checkpoint,dest,asset_base="https://lachlan.lazying.art/EquiSymbol/"):
    torch.set_num_threads(1)
    selected=read(RUN/"transfer.json")["characters"][0]
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab=next(p for c in browser.contexts for p in c.pages if "/EquiSymbol/chat/" in p.url)
        tab.bring_to_front()
        tab.goto(asset_base+"glyphs/?char="+quote(selected["head"]),wait_until="domcontentloaded")
        tab.locator("#chatlink").wait_for(state="visible",timeout=60000)
        tab.locator("#chatlink").click()
        tab.wait_for_url("**/EquiSymbol/chat/**",timeout=30000)
        tab.locator("#preview").wait_for(state="visible")
        buf=tab.locator("#preview").evaluate("""async img=>{
            const b=await(await fetch(img.src)).blob();
            return await new Promise(done=>{const r=new FileReader();r.onload=()=>done(r.result.split(',')[1]);r.readAsDataURL(b);});
        }""")
        picture=base64.b64decode(buf,validate=True)
        tab.locator("#question").fill(QUESTION)
        tab.locator("#limit").select_option("64")
        tab.locator("#send").click()
        meta=tab.locator("#thread .meta")
        meta.wait_for(timeout=120000)
        model,tok,state=restore(checkpoint)
        image=Image.open(io.BytesIO(picture)).convert("L")
        py,_=generate_cached(model,tok,[("user",QUESTION)],image,64)
        out=tab.locator("#thread article").last.locator("p").first.inner_text()
        expected_stop="自然结束" if py["stop"]=="eos" else "达到长度上限"
        if meta.get_attribute("title")!=state["weights"] or out!=py["text"] or expected_stop not in meta.inner_text():
            raise ValueError((out,py["text"],meta.inner_text()))
        dest.mkdir(parents=True,exist_ok=True)
        tab.screenshot(path=str(dest/"character.png"),full_page=True)
        put(dest/"public-character.json",dict(head=selected["head"],question=QUESTION,
            original_page_sha256=hashlib.sha256(picture).hexdigest(),size=image.size,weights=state["weights"],
            step=state["step"],text=out,ids=py["ids"],stop=py["stop"],matches_python=True,
            edition=dict(gloss=selected["opening"],semantic=selected["semantic"],phonetic=selected["phonetic"]),
            screenshot=sha(dest/"character.png")))
        print(selected["head"],repr(out),state["step"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args();check(a.checkpoint,a.destination)
