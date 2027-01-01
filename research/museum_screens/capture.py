"""Screen capture of the complete, addressed publisher paragraph in one view."""

from pathlib import Path
from hashlib import sha256
import io
import json
import math
import os
import time
import unicodedata

from PIL import Image
from playwright.sync_api import sync_playwright

W = Path(".local/stream-v1/museum-screens")
PLAN = Path("research/museum_screens/pages.json")
LANGUAGES = ("en", "sc", "tc")
WIDTH, HEIGHT = 720, 2176


def sha(data):
    return sha256(data).hexdigest()


def signature(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def digest(text):
    return sha(signature(text).encode())


def url(row, lang):
    return row["url"].replace("/en/", "/" + lang + "/")


# Match the complete paragraph by its whitespace-free hash without inserting markup.
# Some Museum of History and Heritage Museum paragraphs end in a double line break.
PARAGRAPHS = r"""
(first)=>{
 let nodes=[...document.querySelectorAll('p')];
 return nodes.map(p=>{
  const r=document.createRange();r.selectNodeContents(p);
  if(first){
    const br=p.querySelector("br");
    if(br)r.setEndBefore(br)
  }
  const b=r.getBoundingClientRect(), style=getComputedStyle(p);
  return {text:r.toString(),w:b.width,h:b.height,x:b.x+scrollX,y:b.y+scrollY,
      face:style.fontFamily,lineHeight:style.lineHeight, size:style.fontSize,
      block:p.className, visible:!!(r.getClientRects().length&&b.width&&b.height)}
 });
}
"""


def collect(p, row, lang):
    address = url(row, lang)
    clock = time.time()
    response = p.goto(address, wait_until="domcontentloaded", timeout=28000)
    if response is None or response.status != 200 or p.url != address:
        raise ValueError(("Source unavailable", p.url))
    base_hash = sha(response.body())
    p.evaluate("()=>document.fonts.ready.then(()=>true)")
    events = []
    p.wait_for_timeout(850)
    if row["expand"]:
        btn = p.locator("a.readmore-toggle:visible").first
        if btn.count() and btn.get_attribute("aria-expanded") != "true":
            btn.click(timeout=5200)
            events.append("readmore")
            p.wait_for_timeout(900)
    key = row["page"] + "-" + lang

    def select():
        allp = p.evaluate(PARAGRAPHS, row["pre_break"])
        hits = [
            (i, a)
            for i, a in enumerate(allp)
            if digest(a["text"]) == row["normalized_sha256"][lang]
        ]
        if not hits:
            q = [
                (i, len(x["text"]), x["text"][:16])
                for i, x in enumerate(allp)
                if len(x["text"]) >= 40
            ]
            raise ValueError(("No exact text match", q[:6]))
        visible = [(i, a) for i, a in hits if a["visible"]]
        if len(visible) != 1:
            raise ValueError(
                ("Visible matches", len(visible), "indices", [x[0] for x in hits])
            )
        return visible[0]

    i, a = select()
    p.locator("p").nth(i).evaluate(
        "(e)=>e.scrollIntoView({block:'center',behavior:'instant'})"
    )
    p.wait_for_timeout(550)
    j, a = select()
    assert i == j
    box = {k: math.floor(a[k]) - 2 for k in ("x", "y")}
    box["width"] = math.ceil(a["w"] + a["x"]) - box["x"] + 2
    box["height"] = math.ceil(a["h"] + a["y"]) - box["y"] + 2
    assert (
        box["x"] >= 0
        and box["y"] >= 0
        and box["width"] <= WIDTH
        and 4 < box["height"] < HEIGHT
    )
    png = p.screenshot(type="png", clip=box, full_page=True, timeout=18000)
    with Image.open(io.BytesIO(png)) as bitmap:
        size = bitmap.size
        assert size == (2 * box["width"], 2 * box["height"])
        bitmap.verify()
    return png, dict(
        key=key,
        page=row["page"],
        lang=lang,
        url=address,
        index=i,
        clip=box,
        request_time=clock,
        run_time=time.time() - clock,
        original=base_hash,
        events=events,
        file=sha(png),
        size=list(size),
        region=a,
    )


def save(key, data):
    with (W / key).open("xb") as f:
        f.write(data)


def main():
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True, parents=True)
    plan = json.loads(PLAN.read_bytes())
    with sync_playwright() as api:
        browser = api.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for row in plan:
                for lang in LANGUAGES:
                    key = row["page"] + "-" + lang
                    if (W / (key + ".json")).exists():
                        continue
                    p = browser.new_page(
                        viewport={"width": WIDTH, "height": HEIGHT},
                        device_scale_factor=2,
                        locale={"en": "en-GB", "sc": "zh-CN", "tc": "zh-HK"}[lang],
                    )
                    p.set_default_timeout(16000)
                    try:
                        png, a = collect(p, row, lang)
                        a["chromium"] = browser.version
                        a["program"] = sha(Path(__file__).read_bytes())
                        a["address_file"] = sha(PLAN.read_bytes())
                        save(key + ".png", png)
                        save(
                            key + ".json",
                            json.dumps(a, ensure_ascii=False, indent=2).encode(),
                        )
                        print(key, a["size"], a["file"][:8], flush=True)
                    except Exception as e:
                        print(key, type(e).__name__, str(e)[:209], flush=True)
                    finally:
                        p.close()
        finally:
            browser.close()


if __name__ == "__main__":
    main()
