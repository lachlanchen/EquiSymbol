"""Offline screenshot instrument. The browser renders no predictions or input IDs."""

from base64 import b64decode
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from radial.stream_folio import png
from research.ink_span import sheets
from research.twin_print import draw
from .study import c, s, FACES, VIEWS


TEMPLATE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<style>
html,body {padding:0;margin:0;color:black;background:white}
#panel {box-sizing:border-box;padding:18px 26px 24px;white-space:pre-wrap;word-break:break-all;font-weight:400;letter-spacing:normal;font-synthesis:none}
p {padding:0;margin:0}
p+p {margin-top:11px}
::highlight(erase) {color:transparent;background:transparent}
</style><body><article id="panel"><p>資料：<span id="text"></span></p><p>問題：<span id="query"></span></p><p>回答：</p></article></body></html>"""
LOAD = """([face,size,pitch,width,p,q])=>{
 CSS.highlights.clear();
 const el=document.getElementById("panel");
 el.style.fontFamily='"'+face+'"';
 el.style.fontSize=size+"px";
 el.style.lineHeight=pitch+"px";
 el.style.width=width+"px";
 document.getElementById("text").textContent=p;
 document.getElementById("query").textContent=q;
 return document.fonts.ready.then(()=>[el.offsetWidth,el.offsetHeight,window.devicePixelRatio,el.scrollWidth]);
}"""
ERASE = """([who,a,b])=>{
 const node=document.getElementById(who).firstChild;
 const r=document.createRange();
 r.setStart(node,a);
 r.setEnd(node,b??node.length);
 CSS.highlights.clear();
 CSS.highlights.set('erase',new Highlight(r));
 return r.toString()
}"""


def read(raw):
    with Image.open(BytesIO(raw)) as im:
        return im.convert("RGB")


def hide(original, erased):
    # Use all channels and original coordinates. Erasing a region must turn ink
    # into white, never move a glyph or change its layout.
    x, y = (np.asarray(read(b)) for b in (original, erased))
    assert x.shape == y.shape
    changed = (x != y).any(2)
    assert changed.any() and y[changed].min() == 255
    m = np.full_like(x, 255)
    m[changed] = x[changed]
    return m


class Paint:
    def __init__(self, context):
        self.page = context.new_page()
        self.page.set_content(TEMPLATE)
        self.tools = context.new_cdp_session(self.page)
        self.tools.send("DOM.enable")
        self.tools.send("CSS.enable")
        self.tools.send("Page.enable")

    def open(self, view, p, q):
        family, size, height, width = FACES[VIEWS.index(view) - 1]
        w, h, scale, extent = self.page.evaluate(
            LOAD, [family, size, height, width, p, q]
        )
        assert w == width and scale == 1 and extent == w and h < 8192
        doc = self.tools.send("DOM.getDocument", {"depth": -1})["root"]["nodeId"]
        node = self.tools.send(
            "DOM.querySelector", dict(nodeId=doc, selector="#panel")
        )["nodeId"]
        # Chromium reports concrete, actually used font faces. Query each paragraph,
        # as getPlatformFontsForNode need not descend through multiple blocks.
        labels = set()
        for selector in ("#text", "#query", "p:last-child"):
            k = self.tools.send(
                "DOM.querySelector", dict(nodeId=node, selector=selector)
            )["nodeId"]
            faces = self.tools.send("CSS.getPlatformFontsForNode", dict(nodeId=k))[
                "fonts"
            ]
            labels.update(a["familyName"] for a in faces if a["glyphCount"])
        if labels != {family}:
            raise RuntimeError("Unexpected renderer faces: " + str(sorted(labels)))
        self.clip = dict(x=0, y=0, width=w, height=h, scale=1)
        self.p, self.q = p, q
        return self.image()

    def image(self):
        snap = self.tools.send(
            "Page.captureScreenshot",
            dict(
                format="png",
                captureBeyondViewport=True,
                clip=self.clip,
                fromSurface=True,
            ),
        )
        data = b64decode(snap["data"], validate=True)
        assert read(data).size == (self.clip["width"], self.clip["height"])
        return data

    def erase(self, span=None):
        if span is None:
            expected = self.q
            args = ["query", 0, None]
        else:
            a, b = span
            expected = self.p[a:b]
            args = [
                "text",
                len(self.p[:a].encode("utf-16-le")) // 2,
                len(self.p[:b].encode("utf-16-le")) // 2,
            ]
        assert expected and self.page.evaluate(ERASE, args) == expected
        return self.image()


@contextmanager
def browser():
    with sync_playwright() as driver:
        path = Path(driver.chromium.executable_path)
        app = driver.chromium.launch(
            executable_path=str(path),
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--disable-component-update",
                "--no-first-run",
            ],
        )
        try:
            context = app.new_context(
                locale="zh-CN",
                device_scale_factor=1,
                viewport={"width": 1024, "height": 924},
                offline=True,
                service_workers="block",
            )
            context.route("**/*", lambda r: r.abort())
            yield Paint(context), dict(version=app.version, binary=c.sha(path), scale=1)
        finally:
            app.close()


def physical(p, q):
    x, _ = sheets.form(p, q, s.STYLES[1])
    assert draw.page(p, q, s.STYLES[1]).convert("L").tobytes() == x.tobytes()
    return png(x)


def target(p, q, span):
    im, unit = sheets.form(p, q, s.STYLES[1])
    patch = Image.new("RGB", im.size, "white")
    for mark in unit:
        if mark.role == 1 and span[0] <= mark.offset < span[1]:
            patch.paste(im.crop(mark.box), mark.box)
    return np.asarray(patch)
