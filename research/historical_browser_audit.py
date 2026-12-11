"""Exercise typed and uploaded ink in Chromium, then replay a normal visual conversation."""

import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
from radial.historical_glyph import modern
from research.historical_glyph_data import WORK, PUBLIC
from research.vision_data import atom

PUBLIC_URL = "https://lachlan.lazying.art/EquiSymbol/glyphs/"
LOCAL_URL = "http://127.0.0.1:8182/glyphs/"


def run(public):
    base = PUBLIC_URL if public else LOCAL_URL
    img = Image.fromarray(255 - modern("休")).resize(
        (224, 224), Image.Resampling.NEAREST
    )
    img.save(WORK / "upload.png")
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp("http://127.0.0.1:9478")
        ctx = browser.contexts[0]
        page = (
            next((t for t in ctx.pages if "/glyphs/" in t.url), None) or ctx.new_page()
        )
        page.goto(base)
        page.bring_to_front()
        page.locator("#study").wait_for(timeout=60000)

        def hashes():
            return page.locator("#grid .pred canvas").evaluate_all("""els=>Promise.all(els.map(async c=>{
             const p=c.getContext("2d").getImageData(0,0,32,32).data;
             const b=Uint8Array.from({length:1024},(_,i)=>p[i*4]===0?1:0);
             return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",b)),x=>x.toString(16).padStart(2,"0")).join("");
            }))""")

        typed = hashes()
        import torch
        from radial.historical_glyph import restore

        torch.set_num_threads(1)
        with torch.inference_mode():
            t = torch.from_numpy(modern("山")).float()[None].expand(6, -1, -1) / 255
            expected = [
                hashlib.sha256(b.tobytes()).hexdigest()
                for b in restore("compact").draw(t, torch.arange(6)).numpy()
            ]
        assert typed == expected
        page.locator("#file").set_input_files(str(WORK / "upload.png"))
        page.locator("#run").click()
        page.wait_for_function(
            "document.getElementById('title').textContent==='上传字形'"
        )
        uploaded = hashes()
        assert uploaded != typed and len(uploaded) == 6
        page.goto(base + "?char=山")
        page.locator("#study").wait_for()
        result = dict(
            url=base,
            typed=typed,
            uploaded=uploaded,
            sources=page.locator("#grid .spec canvas").count(),
            status=page.locator("#status").inner_text(),
        )
        if not public:
            q = "「山」的早期字形像什么？请根据资料回答，再给一个英文译词。"
            page.locator("#question").fill(q)
            with page.expect_response(
                lambda r: r.url.endswith("/v1/chat"), timeout=180000
            ) as rep:
                page.locator("#ask button").click()
            response = rep.value
            assert response.ok
            data = response.json()
            page.wait_for_function("document.querySelectorAll('#turns p').length===2")
            assert data["text"] == page.locator("#turns p").last.inner_text()
            result["chat"] = dict(
                question=q,
                answer=data["text"],
                ids=data["ids"],
                device=data["device"],
                stop=data["stop"],
            )
        dest = Path("evidence/multimodal/historical-glyph") / (
            "web.png" if public else "chat.png"
        )
        if public:
            grid = Path("paper/visual-language/historical-mountain.png")
            page.locator("#grid").screenshot(path=str(grid))
            result["manuscript_grid"] = hashlib.sha256(grid.read_bytes()).hexdigest()
        page.screenshot(path=str(dest), full_page=True)
        result["screenshot"] = hashlib.sha256(dest.read_bytes()).hexdigest()
        atom(
            PUBLIC / ("public-browser.json" if public else "local-browser.json"), result
        )
        print(result.get("chat", {}).get("answer", result["status"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--public", action="store_true")
    run(p.parse_args().public)
