"""Capture real, unlabeled Chromium paragraphs. No network or model invocation."""

import sys
from importlib.metadata import version
import base64
from collections import Counter
from io import BytesIO
from hashlib import sha256

from time import perf_counter
from zipfile import ZipFile, ZipInfo
from PIL import Image, ImageOps
from fontTools.ttLib import TTFont
from playwright.sync_api import sync_playwright
from research.line_eye import sources as data
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read
from research.line_context.reprint import PUBLIC, LOCAL, PLAN, RECIPE, ROOT
from research.pointer_width import enroll
from radial.ilm.tokens import lexicon

PREVIOUS = "a91ea15d2232cc6e192db23bb7c57c310980756d1f99a1df5c56dcd2caced63d"
BROWSER = PUBLIC / "browser.json"
ARCHIVE = LOCAL / "browser.zip"
PAGES = data.PAGES
FONTS = {
    "ming": (*data.FONTS["ming"][:-1], 23),
    "mono": ("Ubuntu Mono", ROOT / "truetype/ubuntu/UbuntuMono-R.ttf", 0, 26),
}
GB = ROOT / "truetype/arphic-gbsn00lp/gbsn00lp.ttf"


def bindings():
    assert sha(RECIPE) == PLAN and sha(data.BROWSER) == PREVIOUS
    return dict(
        plan=PLAN,
        earlier=PREVIOUS,
        original=data.bindings(),
        script=sha(__file__),
        sung=sha(GB),
        fonts={
            k: dict(family=n, file=path.name, sha=sha(path), index=i, px=size)
            for k, (n, path, i, size) in FONTS.items()
        },
    )


def text_inputs():
    """Match a decoded visual question to its original transcript digest and native reprint."""
    earlier = {q["question"] for q in data.load(PREVIOUS)["cases"]}
    assert len(earlier) == 1024
    joint = lexicon()
    closed = set()
    doc = enroll.authorize(PAGES)
    for case, row in zip(doc["cases"], enroll.requests(PAGES), strict=True):
        for lang in (0, 1):
            v = row["questions"][2 * lang + 1]
            assert v["language"] == lang and v["reverse"] == 1
            assert case["questions"][2 * lang + 1]["question"] == v["question"]
            p = enroll.unpack(joint, v["wire"], v["source"])
            names = [joint.known(g) for g in p.cells]
            assert len(p) == v["n"] and None not in names, "Non-invertible original"
            text = "".join(names)
            assert text and "\n" not in text and text == text.strip()
            assert v["question"] not in earlier
            assert enroll.h(text) == v["question"] and v["question"] not in closed
            assert joint.alphabet.spelling.render(text.encode()).strip_labels() == p
            closed.add(v["question"])
            yield (
                dict(
                    split=row["split"],
                    ordinal=row["ordinal"],
                    language=lang,
                    reverse=1,
                    family=case["family"],
                    question=v["question"],
                    visual=v["source"],
                    size=v["n"],
                ),
                text,
            )
    assert len(closed) == 1024


def load(pin):
    if not pin or sha(BROWSER) != pin:
        raise ValueError("First authenticate both browser panels")
    d = read(BROWSER)
    if d["bindings"] != bindings() or sha(ARCHIVE) != d["archive"] or len(d["cases"]) != 2048:
        raise ValueError("Input changed")
    return d


def impressions(pin):
    d = load(pin)
    with ZipFile(ARCHIVE) as z:
        for case in d["cases"]:
            key = case["png"]
            raw = z.read(key + ".png")
            if sha256(raw).hexdigest() != key:
                raise ValueError("Image mismatch")
            yield case, raw


STYLE = """<!doctype html><html lang="zh-Hans"><meta charset=utf-8>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<style>
body {margin:0;color:#17171a;background:white;width:824px}
section {margin:0;display:block;padding:18px 23px;overflow-wrap:anywhere;white-space:pre-wrap;
font-kerning:normal;font-weight:400;letter-spacing:normal;}
section.mono{font-size:26px;font-family:'Ubuntu Mono','AR PL SungtiL GB','Noto Sans CJK SC',monospace;line-height:41px}
section.ming{font-size:23px;font-family:'AR PL UMing CN','Noto Sans CJK SC',serif;line-height:36px}
</style><body></body></html>"""
FILL = """async rows=>{
 document.body.replaceChildren(...rows.map(([text,face])=>{
   const box=document.createElement("section")
   box.className=face
   box.textContent=text
   return box
 }))
 await document.fonts.ready
 return [...document.body.children].map(n=>{
   let b=n.getBoundingClientRect(), css=getComputedStyle(n)
   return [b.top,b.bottom,b.width,n.scrollWidth,n.textContent,parseFloat(css.fontSize)]
 })
}"""


def supported(file, index):
    with TTFont(file, fontNumber=index, lazy=True) as font:
        return {c for c, g in font.getBestCmap().items() if font.getGlyphID(g)}


def captures(page, cdp, rows):
    boxes = page.evaluate(FILL, [[s, f] for _, s, f in rows])
    assert len(boxes) == len(rows) and boxes[0][0] == 0
    height = boxes[-1][1]
    assert height < 8192 and int(height) == height
    raw = cdp.send(
        "Page.captureScreenshot",
        {
            "format": "png",
            "captureBeyondViewport": True,
            "fromSurface": True,
            "clip": {"x": 0, "y": 0, "width": 824, "height": height, "scale": 1},
        },
    )
    doc = cdp.send("DOM.getDocument")["root"]["nodeId"]
    nodes = cdp.send("DOM.querySelectorAll", dict(nodeId=doc, selector="section"))["nodeIds"]
    with Image.open(BytesIO(base64.b64decode(raw["data"], validate=True))) as im:
        assert im.size == (824, height)
        im.load()
        for j, ((item, text, face), (a, b, w, sw, t, size), node) in enumerate(
            zip(rows, boxes, nodes, strict=True)
        ):
            assert (not j or a == boxes[j - 1][1]) and w == 824 and sw == 824 and b > a and text == t
            assert size == FONTS[face][-1]
            first = im.crop((0, a, 824, b)).convert("RGB")
            ink = ImageOps.invert(first.convert("L")).getbbox()
            assert ink and ink[0] > 0 and ink[2] < 824 and ink[1] > 0 and ink[3] < b - a
            buf = BytesIO()
            first.save(buf, "PNG")
            with Image.open(BytesIO(buf.getvalue())) as restored:
                assert restored.tobytes() == first.tobytes() and not restored.info
            actual = cdp.send("CSS.getPlatformFontsForNode", {"nodeId": node})["fonts"]
            assert actual and not any(f["isCustomFont"] for f in actual)
            yield item, text, face, buf.getvalue(), actual, b - a


def main(plan):
    start = perf_counter()
    cg = cpu()
    assert PLAN == plan and not BROWSER.exists() and not ARCHIVE.exists()
    bound = bindings()
    present = {k: supported(path, i) for k, (_, path, i, _) in FONTS.items()}
    cjk = supported(GB, 0)
    fallback = supported(*data.FONTS["regular"][1:3])
    rows = [(r, s, k) for r, s in text_inputs() for k in FONTS]
    assert len(rows) == 2048
    LOCAL.mkdir(parents=True, exist_ok=True)
    temp = ARCHIVE.with_suffix(".writing")
    faces = {k: Counter() for k in FONTS}
    fonts = {k: Counter() for k in faces}
    records = []
    members = set()
    calls = []
    with sync_playwright() as pw, ZipFile(temp, "w") as fp:
        # An ephemeral browser context has no persistent profile.
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        app = dict(chromium=browser.version, playwright=version("playwright"))
        try:
            ctx = browser.new_context(
                viewport={"width": 824, "height": 960}, device_scale_factor=1, offline=True
            )
            page = ctx.new_page()
            page.on("request", lambda req: calls.append(req.resource_type))
            page.set_content(STYLE)
            cdp = ctx.new_cdp_session(page)
            cdp.send("DOM.enable")
            cdp.send("CSS.enable")
            for first in range(0, len(rows), 12):
                for meta, text, face, png, actual, height in captures(
                    page, cdp, rows[first : first + 12]
                ):
                    missing = sum(ord(c) not in present[face] for c in text)
                    gaps = sum(
                        ord(c) not in present[face]
                        and ord(c) not in (cjk if face == "mono" else fallback)
                        for c in text
                    )
                    ip = sha256(png).hexdigest()
                    if ip not in members:
                        fp.writestr(ZipInfo(ip + ".png"), png)
                        members.add(ip)
                    counts = faces[face]
                    counts.update(
                        images=1, characters=len(text), absent_primary=missing, absent_both=gaps
                    )
                    for f in actual:
                        fonts[face][f["familyName"]] += f["glyphCount"]
                    records.append(
                        dict(
                            **meta,
                            face=face,
                            png=ip,
                            actual=actual,
                            height=height,
                            absent_primary=missing,
                            absent_both=gaps,
                            absent_all=sum(
                                ord(c) not in present[face]
                                and ord(c) not in fallback
                                and (face != "mono" or ord(c) not in cjk)
                                for c in text
                            ),
                        )
                    )
                if first % 240 == 0:
                    print("images", len(records), flush=True)
            ctx.close()
        finally:
            browser.close()
    assert not calls and len(records) == len(rows)
    assert bindings() == bound
    with ZipFile(temp) as z:
        assert z.testzip() is None and len(z.namelist()) == len(members)
        for ip in members:
            assert sha256(z.read(ip + ".png")).hexdigest() == ip
    out = receipt(cg, start)
    assert out["seconds"] < 2700 and not out["swap_bytes"]
    temp.rename(ARCHIVE)
    write(
        BROWSER,
        dict(
            bindings=bound,
            script=sha(__file__),
            archive=sha(ARCHIVE),
            browser=app,
            network_requests=len(calls),
            images=len(members),
            counts=faces,
            fonts=fonts,
            cases=records,
            cost=out,
        ),
    )
    print(sha(BROWSER), faces, fonts, out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
