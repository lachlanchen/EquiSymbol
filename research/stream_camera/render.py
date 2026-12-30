"""Source-only browser capture. Coordinate records are for grading after response closure."""

from io import BytesIO
from base64 import b64encode
from zipfile import ZipFile, ZIP_STORED
from time import perf_counter
import sys
from PIL import Image
from playwright.sync_api import sync_playwright, Error, TimeoutError as Deadline
from . import study as s, select
from .study import c

FACES = {
    "page": (
        744,
        1,
        16,
        26,
        30,
        "#202526",
        "#ffffff",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "8f2c103bfa3fd5de71f1b92b18f21906b5a26871fb7e19a9a4c9af539c3cc7ab",
    ),
    "phone": (
        390,
        2,
        18,
        26,
        19,
        "#f2f5f2",
        "#14181c",
        "/usr/share/fonts/truetype/lato/Lato-Regular.ttf",
        "6f6940be0835c3ddec9199e5fc42be4cbc61ebcfd58c623fdf719366253f1780",
    ),
}
VIEWS = tuple(FACES)
MEDIA = "screens.zip"
ADDRESSES = "screens.jsonl.gz"
GEOMETRY = "centers.jsonl.gz"
FONTLOAD = """async () => {await document.fonts.load("16px Study");await document.fonts.ready;
return document.fonts.check("16px Study");}"""
LAYOUT = """(text) => {
 const box=document.querySelector("main"),scale=window.devicePixelRatio;
 box.textContent=text;
 const origin=box.getBoundingClientRect(), rects=[];
 const range=new Range();
 let i=0;
 for (const rune of text) {
    range.setStart(box.firstChild,i);
    i+=rune.length;
    range.setEnd(box.firstChild,i);
    const rect=range.getBoundingClientRect();
    rects.push([scale*(rect.x+rect.width/2-origin.x),scale*(rect.y+rect.height/2-origin.y), scale*rect.width,scale*rect.height]);
 }
 return {boxes:rects, height:Math.round(scale*origin.height),width:Math.round(scale*origin.width),scroll:box.scrollWidth};
}"""


def open_face(browser, name):
    width, factor, em, leading, padding, top, bg, font, pin = FACES[name]
    data = b64encode(c.check(font, pin).read_bytes()).decode("ascii")
    pg = browser.new_page(
        viewport={"width": width, "height": 720},
        device_scale_factor=factor,
        locale="en-US",
        timezone_id="UTC",
        offline=True,
    )
    pg.set_content(f"""<!doctype html><meta charset=utf-8>
        <style>@font-face {{font-family:Study;src:url(data:font/ttf;base64,{data}) format('truetype')}}
        * {{margin:0;padding:0;box-sizing:border-box}}
        body {{background:{bg}}}
        main {{font:400 {em}px/{leading}px Study, sans-serif;
        color:{top};background:{bg};padding:18px {padding}px;width:100%;
        white-space:pre-wrap;overflow-wrap:anywhere;hyphens:none}}
        </style><main lang=en></main>""")
    if not pg.evaluate(FONTLOAD):
        raise RuntimeError("Requested font unavailable")
    return pg


def capture(page, text):
    try:
        page.evaluate("()=>window.scrollTo(0,0)")
        layout = page.evaluate(LAYOUT, text)
        w, h = layout["width"], layout["height"]
        if min(w, h) < 2 or w * h > 16_000_000:
            raise ValueError("screen limits")
        data = page.screenshot(
            type="png",
            animations="disabled",
            clip={
                "x": 0,
                "y": 0,
                "width": w / page.evaluate("devicePixelRatio"),
                "height": h / page.evaluate("devicePixelRatio"),
            },
            full_page=True,
        )
        with Image.open(BytesIO(data)) as pic:
            assert pic.size == (w, h)
            pic.verify()
        assert len(layout["boxes"]) == len(text)
        return data, layout, None
    except (ValueError, Deadline, Error) as e:
        return None, None, type(e).__name__


def main(pin):
    t, b = s.begin(
        "render",
        c.check(s.path("source"), pin),
        s.R / "render.py",
        s.R / "select.py",
        *[c.check(path, digest) for *_, path, digest in FACES.values()],
    )
    src = s.read("source", pin)
    roster = list(s.rows(src, select.SOURCES))
    assert len(roster) == src["pages"]
    start = perf_counter()
    rows = []
    positions = []
    digest = set()
    labels = {k: dict(ok=0, unavailable=0, pixels=0) for k in VIEWS}
    with sync_playwright() as tool, ZipFile(
        s.W / MEDIA, "x", compression=ZIP_STORED
    ) as archive:
        browser = tool.chromium.launch(headless=True)
        try:
            version = browser.version
            for kind in VIEWS:
                page = open_face(browser, kind)
                stats = labels[kind]
                for j, r in enumerate(roster):
                    pictures = []
                    lattice = []
                    for v in [r["passage"], *r["questions"]]:
                        data, frame, error = capture(page, v)
                        lattice.append(frame)
                        if error is not None:
                            stats["unavailable"] += 1
                            pictures.append(dict(error=error, sha=None))
                            continue
                        stats["ok"] += 1
                        addr = c.digest(data)
                        size = [frame["width"], frame["height"]]
                        stats["pixels"] += size[0] * size[1]
                        pictures.append(dict(sha=addr, error=None, size=size))
                        if addr not in digest:
                            archive.writestr(addr, data)
                            digest.add(addr)
                    common = dict(id=r["id"], view=kind, index=j)
                    rows.append(dict(**common, images=pictures))
                    positions.append(dict(**common, items=lattice))
                    if j % 32 == 31:
                        print(
                            kind,
                            j + 1,
                            stats["unavailable"],
                            round(perf_counter() - start, 1),
                            flush=True,
                        )
                page.close()
        finally:
            browser.close()
    assert len(rows) == 2 * len(roster)
    files = {
        MEDIA: c.sha(s.W / MEDIA),
        ADDRESSES: c.rows(s.W / ADDRESSES, rows),
        GEOMETRY: c.rows(s.W / GEOMETRY, positions),
    }
    assert (s.W / MEDIA).stat().st_size < 600 << 20
    s.finish(
        "render",
        t,
        b,
        source=pin,
        files=files,
        browser=version,
        distinct=len(digest),
        totals=labels,
        verified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
